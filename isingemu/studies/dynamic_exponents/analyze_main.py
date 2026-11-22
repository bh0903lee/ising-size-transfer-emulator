"""Main analysis (preregistered estimands, gates and the matched-comparison diagnostic layer), run after every job of the job list
is complete.  python analyze_main.py [OUT_DIR]  -> results_main.json, RESULT_TABLE.md, expected_jobs_used.json
(OUT_DIR default: $DZ_ANALYSIS_OUT or $ISEMU_WORK/dynamic_exponents; inputs from $DZ_RAW, job list from $DZ_JOBS, default
experiments/dynamic_exponents/configs/jobs_main.txt)
Runs on CPU (DZ_DEVICE defaults to cpu here, so obs.acov_chains runs on CPU in chain chunks, dz.acov_chunked) under a hard
data-segment cap RLIMIT_DATA = DZ_ANALYSIS_MEM_GB (default 8 GiB; counts heap + anonymous mmaps, i.e. numpy/torch arrays, not the
~4.7 GB of mapped CUDA libraries).
Bootstrap: E1 independent chain resampling per (model, L); E2 paired (same weights for truth and each emulator, x0 shared by chain index);
E3 independent. Seed means are taken inside each bootstrap replicate (CI conditional on the 3 seeds; seed SD reported separately).
Gates first: a decision whose units do not all pass is NOT_ASSESSABLE (never re-averaged over the remaining seeds); failing units are kept
and listed. Exponents are effective exponents (z_tau over L = 32-128, z_q in a fixed time window), not the asymptotic z."""
import os, sys, json, math, resource
os.environ.setdefault('DZ_DEVICE', 'cpu')
MEM_GB = float(os.environ.get('DZ_ANALYSIS_MEM_GB', 8))


def set_mem_cap(gb=MEM_GB):
    lim = int(gb * 2 ** 30); resource.setrlimit(resource.RLIMIT_DATA, (lim, lim)); return lim


import numpy as np  # noqa: E402
import dz  # noqa: E402
R = dz.RAW; Ls = [32, 64, 128]; SEEDS = [1, 2, 3]; NB = dz.NB
NOTE = ('Exponents are effective: z_tau is the OLS slope over L = 32, 64, 128 without correction terms; z_q is the slope in a fixed '
        'time window after an infinite-T quench (initial slip, finite size). Neither is the asymptotic dynamic exponent z. '
        'Seed-mean CIs are conditional on the three fixed seeds; seed_sd is the between-seed spread, reported separately.')


def eqf(tag, L): return os.path.join(R, f'dz-eq_{tag}_L{L}.npz')
def qf(tag, L): return os.path.join(R, f'dz-q_{tag}_L{L}.npz')


# ---------- expected-job manifest (pre-result rule)
# The analysis never takes a file's own identity as the truth. For every unit (eq|quench, tag, L) it builds the EXPECTED identity from
# the registered plan (JOBS = the job list) and the pinned model registry (dz.MODELS: checkpoint sha256 or training manifest ->
# loaded state-dict sha256), and the exact int32 array shapes. A unit that is not in the plan, whose model cannot be verified, whose
# file is unreadable or whose identity/shape differs is a FAILED unit (gate.passed = False, checks.file_valid = False) and so makes
# every decision / seed mean that uses it NOT_ASSESSABLE; it is never dropped from a seed mean.
JOBS = os.environ.get('DZ_JOBS') or str(dz.isingemu.path('../experiments/dynamic_exponents/configs/jobs_main.txt'))
RUN_DEVICE_TYPE = os.environ.get('DZ_RUN_DEVICE_TYPE', 'cuda')  # the main runs are GPU runs
EXPECTED = None


def build_expected(jobs_file=None, device_type=None):
    """{(mode, tag, L): dict(job, identity, shapes, model, error)} from the registered plan only."""
    jobs_file = jobs_file or JOBS; device_type = device_type or RUN_DEVICE_TYPE; models = {}; ex = {}
    for line in open(jobs_file):
        if not line.strip() or line.startswith('#'): continue
        j = dz.parse_job(line)
        if j['mode'] == 'train': continue
        key = (j['mode'], j['tag'], j['L'])
        if key in ex: raise ValueError(f'duplicate registered unit {key} in {jobs_file}')
        ent = dict(job=j, identity=None, shapes=None, model=None, error=None)
        try:
            if j['kind'] != 'truth':
                mk = (j['name'], j['seed'])
                if mk not in models:
                    try: models[mk] = dz.model_identity(*mk)
                    except Exception as exc: models[mk] = exc
                if isinstance(models[mk], Exception): raise models[mk]
                ent['model'] = {k: v for k, v in models[mk].items()}
            ent['identity'], ent['shapes'] = dz.expected_identity(j, None if j['kind'] == 'truth' else ent['model']['state_sha256'], device_type)
        except Exception as exc:
            ent['error'] = f'model not verifiable: {exc!r}'
        ex[key] = ent
    return ex


def expected():
    global EXPECTED
    if EXPECTED is None: EXPECTED = build_expected()
    return EXPECTED


def failed_unit(why):
    return dict(passed=False, checks=dict(file_valid=False), error=why)


def load_unit(mode, tag, L):
    """-> (arrays, identity, entry) or raises with the reason. File path from the registered job, compared with its expected identity."""
    ent = expected().get((mode, tag, L))
    if ent is None: raise dz.IdentityMismatch(f'unit {(mode, tag, L)} is not in the registered plan {JOBS}')
    if ent['error']: raise dz.IdentityMismatch(ent['error'])
    path = (eqf if mode == 'eq' else qf)(tag, L)
    if os.path.basename(path) != ent['job']['file']: raise dz.IdentityMismatch(f'{path}: not the registered file name {ent["job"]["file"]}')
    d, ident = dz.load_final(path, ent['identity'], ent['shapes']); return d, ident, ent


def tau(tag, L, wseed):
    """One tau unit: (model tag, L). Unknown/unverifiable/missing/invalid/mismatching file -> failed unit (kept, NOT_ASSESSABLE downstream).
    Record and burn lengths for the estimability gate come from the REGISTERED job, not from the file."""
    try:
        d, ident, ent = load_unit('eq', tag, L)
    except Exception as exc:
        return dict(point=float('nan'), boot=np.full(NB, np.nan), gate=failed_unit(repr(exc)))
    A = d['A']; r = dz.tau_m2_full(A, L, W=dz.wmat(ent['job']['chains'], NB, wseed))
    gt = dz.tau_gates(r, A, L, ent['job']['nrec_sw'], ent['job']['burn_sw']); gt['checks']['file_valid'] = True
    gt['identity_sha256'] = dz.hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    return dict(point=r['point'], boot=r['boot'], closed=r['closed'], boot_closed_frac=r['boot_closed_frac'], gate=gt)


def tau_report(v):
    return dict(point=v['point'], ci=dz.ci(v['boot']) if np.all(np.isfinite(v['boot'])) else None, gate=v['gate'])


def e1(T, tags):
    """Delta z_tau (seed mean over `tags`) vs truth, gated on all (tag, L) units incl. truth."""
    zt = {t: (float(dz.z_tau(Ls, [T[t][L]['point'] for L in Ls])), dz.z_tau(Ls, [T[t][L]['boot'] for L in Ls])) for t in ['truth'] + tags}
    units = {f'{t}_L{L}': T[t][L]['gate'] for t in ['truth'] + tags for L in Ls}
    dmean_b = np.mean([zt[t][1] for t in tags], 0) - zt['truth'][1]; dmean_p = float(np.mean([zt[t][0] for t in tags]) - zt['truth'][0])
    c = dz.ci(dmean_b) if np.all(np.isfinite(dmean_b)) else [float('nan')] * 2
    dec, bad = dz.gated(units, dz.decide_z, c, dmean_p)
    per = {}
    for t in tags:
        u = {k: v for k, v in units.items() if k.startswith(('truth_', t + '_'))}; db = zt[t][1] - zt['truth'][1]; dp = zt[t][0] - zt['truth'][0]
        cs = dz.ci(db) if np.all(np.isfinite(db)) else [float('nan')] * 2; ds, bs = dz.gated(u, dz.decide_z, cs, dp)
        per[t] = dict(point=float(dp), ci=cs, decision=ds, failing_units=bs)
    return dict(z_eff={t: dict(point=v[0], ci=dz.ci(v[1]) if np.all(np.isfinite(v[1])) else None) for t, v in zt.items()},
                dz_mean=dict(point=dmean_p, ci_conditional_on_seeds=c, half_width=float(np.diff(c)[0] / 2), decision=dec, failing_units=bad),
                dz_seed=per, seed_sd=float(np.std([zt[t][0] for t in tags], ddof=1)))


def e2(tags, wbase):
    """Paired quench comparison. Pre-result rule: the paired bootstrap (one W for truth and every emulator) is used only
    when every unit is the registered job (identity incl. x0_label, batch, chains) AND its recorded t = 0 row A[0] equals the truth
    unit's A[0] chain by chain (A[0] depends only on x0, so this verifies the same initial conditions in the same chain order). A unit
    that fails this is a failed unit (check paired_initial_conditions = False) -> NOT_ASSESSABLE; there is no unpaired fallback and
    W is never rebuilt for a different chain count (W is built once from the registered chain count)."""
    out = {}
    for L, win in [(128, (16, 256)), (128, (64, 1024)), (64, (16, 256)), (32, (16, 256))]:
        res = {}; units = {}; ref = None; ent_t = expected().get(('quench', 'truth', L))
        W = dz.wmat(ent_t['job']['chains'], NB, wbase + L + win[0]) if ent_t is not None else None
        for t in ['truth'] + tags:
            try:
                d, ident, ent = load_unit('quench', t, L); A = d['A']
                if W is None or A.shape[1] != W.shape[1]: raise dz.IdentityMismatch('chain count differs from the registered truth unit')
                if t == 'truth': ref = (A[0].copy(), {k: ident[k] for k in ('x0_label', 'batch', 'chains', 'prefix')})
                else:
                    pair_ok = ref is not None and ref[1] == {k: ident[k] for k in ('x0_label', 'batch', 'chains', 'prefix')} and np.array_equal(A[0], ref[0])
                    if not pair_ok:
                        res[t] = (float('nan'), None); units[f'{t}_L{L}'] = dict(passed=False, checks=dict(file_valid=True, paired_initial_conditions=False),
                            error='initial conditions / chain order not verified equal to the truth unit (or truth unit failed)'); continue
            except Exception as exc:
                res[t] = (float('nan'), None); units[f'{t}_L{L}'] = failed_unit(repr(exc)); continue
            zp, zb = dz.z_quench(A, L, win, W); res[t] = (zp, zb); units[f'{t}_L{L}'] = g = dz.quench_gates(A, L, win, zp, zb)
            g['checks']['file_valid'] = True; g['checks']['paired_initial_conditions'] = True
        nanb = np.full(NB, np.nan); bt = lambda t: res[t][1] if res[t][1] is not None else nanb
        db = np.mean([bt(t) for t in tags], 0) - bt('truth'); dp = float(np.mean([res[t][0] for t in tags]) - res['truth'][0])
        c = dz.ci(db) if np.all(np.isfinite(db)) else [float('nan')] * 2; dec, bad = dz.gated(units, dz.decide_z, c, dp)
        per = {}
        for t in tags:
            u = {k: units[k] for k in (f'truth_L{L}', f'{t}_L{L}')}; d_b = bt(t) - bt('truth'); d_p = res[t][0] - res['truth'][0]
            cs = dz.ci(d_b) if np.all(np.isfinite(d_b)) else [float('nan')] * 2; ds, bs = dz.gated(u, dz.decide_z, cs, d_p)
            per[t] = dict(point=float(d_p), ci=cs, decision=ds, failing_units=bs)
        out[f'L{L}_{win[0]}-{win[1]}'] = dict(primary=(L == 128 and win == (16, 256)), units=units, paired_bootstrap=True,
            z_eff={t: dict(point=res[t][0], ci=dz.ci(res[t][1]) if res[t][1] is not None and np.all(np.isfinite(res[t][1])) else None) for t in res},
            dz_mean=dict(point=dp, ci_conditional_on_seeds=c, half_width=float(np.diff(c)[0] / 2), decision=dec, failing_units=bad),
            dz_seed=per, seed_sd=float(np.std([res[t][0] for t in tags], ddof=1)))
    return out


def logr(L, tt, names, wbase):
    lr = {}
    for name in names:
        for s in SEEDS:
            te = tau(f'{name}_s{s}', L, wbase + L + 10 * s + (5 if name == 'C4r5h2' else 0))
            with np.errstate(divide='ignore', invalid='ignore'):
                lr[(name, s)] = dict(point=math.log(te['point'] / tt['point']) if te['point'] > 0 and tt['point'] > 0 else float('nan'),
                                     boot=np.log(te['boot'] / tt['boot']), gate=te['gate'])
    return lr


def bmean(lr, name):
    b = np.mean([lr[(name, s)]['boot'] for s in SEEDS], 0); p = float(np.mean([lr[(name, s)]['point'] for s in SEEDS]))
    return p, b, (dz.ci(b) if np.all(np.isfinite(b)) else [float('nan')] * 2)


def per_seed(lr):
    return {f'{n}_s{s}': dict(ratio=math.exp(v['point']) if math.isfinite(v['point']) else None,
                              ci=[math.exp(c) for c in dz.ci(v['boot'])] if np.all(np.isfinite(v['boot'])) else None, gate=v['gate'])
            for (n, s), v in lr.items()}


def main(out_dir=None, mem_cap=True):
    """Full analysis -> out_dir/results_main.json, RESULT_TABLE.md, expected_jobs_used.json. Returns the result dict."""
    out_dir = out_dir or str(dz.isingemu.work_path('dynamic_exponents'))
    os.makedirs(out_dir, exist_ok=True)
    if mem_cap: set_mem_cap()
    ex = expected()
    json.dump({'|'.join(map(str, k)): dict(file=v['job']['file'], line=v['job']['line'], identity=v['identity'], shapes=v['shapes'],
                                            model=v['model'], error=v['error']) for k, v in ex.items()},
              open(os.path.join(out_dir, 'expected_jobs_used.json'), 'w'), indent=1)
    out = dict(note=NOTE, gate_rule=dz.GATE, expected_jobs=dict(jobs_file=JOBS, run_device_type=RUN_DEVICE_TYPE, units=len(ex),
               unverifiable_units=sorted('|'.join(map(str, k)) for k, v in ex.items() if v['error'])), E1={}, E2={}, E3={}, D_I5H1={})
    # ---------- E1: z_tau over L = 32, 64, 128 (pilot checkpoints C4r5 s1-3)
    T = {}; k = 0
    for tag in ['truth'] + [f'C4r5_s{s}' for s in SEEDS] + [f'I5H1_s{s}' for s in SEEDS]:
        T[tag] = {}
        for L in Ls: k += 1; T[tag][L] = tau(tag, L, 100 + k)
    out['E1'] = dict(tau={t: {L: tau_report(T[t][L]) for L in Ls} for t in ['truth'] + [f'C4r5_s{s}' for s in SEEDS]},
                     **e1(T, [f'C4r5_s{s}' for s in SEEDS]))
    # ---------- E2: quench z_q (primary L128 [16,256]; aux windows/sizes)
    out['E2'] = e2([f'C4r5_s{s}' for s in SEEDS], 7000)
    # ---------- E3: memory, ln r at Tc (primary L32, aux L64); pilot checkpoints only (H1 = C4r5, H2 = C4r5h2)
    for L in (32, 64):
        tt = tau('truth', L, 9000 + L); lr = logr(L, tt, ('C4r5', 'C4r5h2'), 9100)
        Bc, Bc_b, Bc_ci = bmean(lr, 'C4r5'); Bh, Bh_b, Bh_ci = bmean(lr, 'C4r5h2'); diff_b = np.abs(Bc_b) - np.abs(Bh_b)
        dci = dz.ci(diff_b) if np.all(np.isfinite(diff_b)) else [float('nan')] * 2
        units = dict({f'truth_L{L}': tt['gate']}, **{f'{n}_s{s}_L{L}': v['gate'] for (n, s), v in lr.items()})
        dec, bad = dz.gated(units, dz.decide_memory, dci, Bh_ci)
        out['E3'][f'L{L}'] = dict(primary=(L == 32), scope='pilot checkpoints (C4r5 s1-3 vs C4r5h2 s1-3); not the matched-comparison nets',
            B_c=dict(point=Bc, ci_conditional_on_seeds=Bc_ci, seed_sd=float(np.std([lr[('C4r5', s)]['point'] for s in SEEDS], ddof=1))),
            B_h=dict(point=Bh, ci_conditional_on_seeds=Bh_ci, seed_sd=float(np.std([lr[('C4r5h2', s)]['point'] for s in SEEDS], ddof=1))),
            absdiff=dict(point=abs(Bc) - abs(Bh), ci=dci), decision=dec, failing_units=bad, per_seed=per_seed(lr), truth_gate=tt['gate'])
    # ---------- D: dynamics-diagnostic layer on the matched-comparison rollout_val-selected H1 nets used by the driven protocols
    i5 = [f'I5H1_s{s}' for s in SEEDS]
    d = dict(scope='matched-comparison contract-0 rollout_val-selected C4r5 (H1) emu_s1-3 = the driven-protocol nets; diagnostic '
                   'layer, separate from E1-E3; not compared with the pilot H2 nets', E1=e1(T, i5), E2=e2(i5, 7000))
    for L in (32, 64):
        tt = tau('truth', L, 9000 + L); lr = logr(L, tt, ('I5H1',), 9300); B, Bb, Bci = bmean(lr, 'I5H1')
        units = dict({f'truth_L{L}': tt['gate']}, **{f'I5H1_s{s}_L{L}': v['gate'] for (n, s), v in lr.items()})
        bad = sorted(k for k, v in units.items() if not v['passed'])
        d[f'logr_L{L}'] = dict(primary=(L == 32), B_i5=dict(point=B, ci_conditional_on_seeds=Bci, seed_sd=float(np.std([lr[('I5H1', s)]['point'] for s in SEEDS], ddof=1))),
                               status='REPORTED' if not bad else 'NOT_ASSESSABLE', failing_units=bad, per_seed=per_seed(lr))
    out['D_I5H1'] = d
    json.dump(out, open(os.path.join(out_dir, 'results_main.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
    f3 = lambda x: f'{x:+.3f}' if x is not None and math.isfinite(x) else 'nan'
    L_ = ['| estimand | Δ (seed mean) | 95% CI (conditional on seeds) | seed SD | decision | failing units |', '|---|---|---|---|---|---|']
    L_.append(f"| E1 Δz_τ,eff (pilot H1) | {f3(out['E1']['dz_mean']['point'])} | {out['E1']['dz_mean']['ci_conditional_on_seeds']} | {out['E1']['seed_sd']:.3f} | {out['E1']['dz_mean']['decision']} | {out['E1']['dz_mean']['failing_units']} |")
    for k_, v in out['E2'].items():
        L_.append(f"| E2 Δz_q,eff {k_}{' (primary)' if v['primary'] else ''} (pilot H1) | {f3(v['dz_mean']['point'])} | {v['dz_mean']['ci_conditional_on_seeds']} | {v['seed_sd']:.3f} | {v['dz_mean']['decision']} | {v['dz_mean']['failing_units']} |")
    for k_, v in out['E3'].items():
        L_.append(f"| E3 memory {k_}{' (primary)' if v['primary'] else ''} (pilot) | B_c {f3(v['B_c']['point'])}, B_h {f3(v['B_h']['point'])} | absdiff {v['absdiff']['ci']} | — | {v['decision']} | {v['failing_units']} |")
    L_.append(f"| D Δz_τ,eff (matched-comparison H1 nets) | {f3(d['E1']['dz_mean']['point'])} | {d['E1']['dz_mean']['ci_conditional_on_seeds']} | {d['E1']['seed_sd']:.3f} | {d['E1']['dz_mean']['decision']} | {d['E1']['dz_mean']['failing_units']} |")
    for k_, v in d['E2'].items():
        L_.append(f"| D Δz_q,eff {k_}{' (primary)' if v['primary'] else ''} (matched H1) | {f3(v['dz_mean']['point'])} | {v['dz_mean']['ci_conditional_on_seeds']} | {v['seed_sd']:.3f} | {v['dz_mean']['decision']} | {v['dz_mean']['failing_units']} |")
    for L in (32, 64):
        v = d[f'logr_L{L}']; L_.append(f"| D ln τ ratio L{L} (matched H1) | {f3(v['B_i5']['point'])} | {v['B_i5']['ci_conditional_on_seeds']} | {v['B_i5']['seed_sd']:.3f} | {v['status']} | {v['failing_units']} |")
    L_.append(''); L_.append(NOTE)
    open(os.path.join(out_dir, 'RESULT_TABLE.md'), 'w').write('\n'.join(L_) + '\n'); print('\n'.join(L_))
    return out


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ.get('DZ_ANALYSIS_OUT'))
