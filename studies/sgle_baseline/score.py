"""N17 lock, truth-after-lock and score stages (PLAN.md section 7).

lock   LOCK.json = sha256 of the cfg, every code file of the freeze list, the fit / gate / selection records and every
       prediction npz (+ its sidecar). Written once (exclusive create); fit, gate, select and predict refuse afterwards.
truth  the fresh reference: microscopic heat-bath runs of the frozen dxi.run_driven('truth', ...) with the RNG label
       (eval.rng_root, 'truth|<first 16 hex of sha256(LOCK.json)>', 'P<P>', L); refuses without a verified LOCK; the
       sidecar records the lock sha, so a truth can only belong to the lock it was generated after.
score  every reference of cfg['eval']['references'] (the fresh one and the existing N12 / N8 truths) with the frozen
       dxi functions, imported unchanged: Run, quant, truth_block, noise_half, model_block, stationarity, paired.
       Eligibility of every unit and every pair comes from studies/driven_addons/eligibility.py (derive, imported):
       unit eligible = reference AND model periodic-stationary on the window; a paired contrast sGLE vs emulator is
       eligible only when the reference, the sGLE unit and the emulator unit are all stationary. Eligible pairs
       ('steady_state') and the others ('finite_window', a finite-time-window diagnostic) are reported separately.
       Audit 12-05 (N17-01): score.json 'primary' holds the fresh-truth reference ONLY; the existing N12 / N8 truths go to
       'reevaluation_existing_refs' (re-evaluation on existing references, the same sGLE predictions; never pooled with
       the primary result and never an independent replication). score.md has the two sections in that order.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    d = h.hexdigest()
    return _release_map().get(d, d)


def _release_map():
    """Released files edited for release are identified by their original sha256 (see h2hlib.lock.release_map): the
    reference RNG label is derived from the LOCK.json digest."""
    sys.path.insert(0, str(NEXT / 'headtohead'))
    from h2hlib.lock import release_map
    return release_map()


def import_dxi():
    if str(NEXT / 'driven_xi') not in sys.path:
        sys.path.insert(0, str(NEXT / 'driven_xi'))
    import dxi  # noqa: E402  (frozen; imported unchanged)
    return dxi


def import_eligibility():
    if str(NEXT / 'driven_addons') not in sys.path:
        sys.path.insert(0, str(NEXT / 'driven_addons'))
    import eligibility  # noqa: E402  (imported unchanged)
    return eligibility


class WaitForReferences(Exception):
    """Required reference / emulator files do not exist yet (r3, M5): the stage exits with the wait code and the launcher
    retries later. The missing entries are written to score_pending.json (or lock_pending.json)."""


class ProvenanceFailure(Exception):
    """An existing reference or an imported emulator file does not verify against its source LOCK / truth manifest
    (r2a, M02): nothing of that reference is scored as a normal result."""


def source_provenance(base, preds=(), truths=()):
    """r2a (M02): verify files of an existing study OUT (base) against its own records before they are used:
    - base/LOCK.json exists; every needed prediction (path relative to base) is a member of LOCK 'predictions' with the
      recorded sha256 (content binding, as h2hlib.lock.Locked does);
    - every needed truth file is listed, unchanged, in base/truth/TRUTH_MANIFEST.json whose lock_sha is the digest of
      base/LOCK.json (h2hlib.lock.verify_truth_manifest; extra or changed truth files elsewhere are reported), and the
      npz carries the same lock_sha (dxi writes it into every truth npz);
    - historical code changes (LOCK 'code' files whose sha differs today) are RECORDED, not blocking: they do not change
      the locked prediction / truth contents.
    Returns dict(ok, problems, historical_code_changed, lock_sha256)."""
    from h2hlib import lock as hlock
    base = Path(base); lk = base / 'LOCK.json'; bad = []
    if not lk.exists():
        return dict(ok=False, problems=[f'{os.path.relpath(base, P3)}: no LOCK.json'], historical_code_changed=[], lock_sha256=None)
    rec = json.loads(lk.read_text()); d = sha256(lk)
    for r in preds:
        h = rec.get('predictions', {}).get(str(r))
        if h is None:
            bad.append(f'{r}: not a member of the source LOCK')
        elif not (base / r).exists() or sha256(base / r) != h:
            bad.append(f'{r}: content differs from the source LOCK')
    if truths:
        tm = hlock.verify_truth_manifest(base, d)
        if not (base / 'truth' / 'TRUTH_MANIFEST.json').exists():
            bad.append('no truth manifest')
        else:
            man = json.loads((base / 'truth' / 'TRUTH_MANIFEST.json').read_text())
            if not tm.get('lock_match'):
                bad.append('truth manifest belongs to another LOCK')
            for r in truths:
                if str(r) not in man['files']:
                    bad.append(f'{r}: not in the truth manifest')
                elif str(r) in tm.get('changed', []):
                    bad.append(f'{r}: content differs from the truth manifest')
                else:
                    with np.load(base / r) as z:
                        if 'lock_sha' not in z.files or str(z['lock_sha']) != d:
                            bad.append(f'{r}: truth npz not bound to the source LOCK (lock_sha)')
    hist = [p for p, h in rec.get('code', {}).items() if not os.path.exists(p) or sha256(p) != h]
    return dict(ok=not bad, problems=bad, historical_code_changed=hist, lock_sha256=d)


def emu_source(f):
    """The study OUT that produced an emulator prediction file .../<OUT>/pred/<name>.npz, and its path relative to it."""
    f = Path(f); return f.parent.parent, os.path.relpath(f, f.parent.parent)


def ref_truth(cfg, out, ref, P):
    L = cfg['eval']['L']
    return (Path(out) if ref['kind'] == 'fresh' else (HERE / ref['dir']).resolve()) / 'truth' / f'truth_P{P}_L{L}.npz'


def ref_emu(ref, P):
    """{name: (npz path, source cfg_effective path)} of the emulator predictions paired with this reference at P."""
    return {n: ((HERE / d['path']).resolve(), (HERE / d['cfg']).resolve()) for n, by in ref.get('emu', {}).items() for q, d in by.items() if int(q) == int(P)}


def ref_periods(cfg, ref):
    return ref.get('periods', [x[0] for x in cfg['eval']['periods']])


def missing_inputs(cfg, out, refs, need_truth=True):
    miss = []
    for ref in refs:
        if ref['kind'] == 'existing' and not ((HERE / ref['dir']) / ref['scoring_cfg']).exists():
            miss.append(dict(reference=ref['name'], what='scoring_cfg', path=str(HERE / ref['dir'] / ref['scoring_cfg'])))
        for P in ref_periods(cfg, ref):
            if need_truth and not ref_truth(cfg, out, ref, P).exists():
                miss.append(dict(reference=ref['name'], P=P, what='truth', path=os.path.relpath(ref_truth(cfg, out, ref, P), P3)))
            for n, (f, c) in ref_emu(ref, P).items():
                for what, x in (('emulator prediction ' + n, f), ('emulator cfg ' + n, c)):
                    if not x.exists():
                        miss.append(dict(reference=ref['name'], P=P, what=what, path=os.path.relpath(x, P3)))
    return miss


def proto(cfg, P):
    """Drive protocol of period P in dxi's format (the same keys as dxi.proto_of)."""
    ev = cfg['eval']; ws, re = ev['window'][str(P)]; n = dict(ev['periods'])[P]
    return dict(name=f'P{P}', **ev['drive'], period=P, n_periods=n, rec_every=re, burn=ev['burn'], window_start=ws)


def pred_file(out, cand, P, L):
    return Path(out) / 'pred' / f'sgle_{cand}_P{P}_L{L}.npz'


# ------------------------------------------------------------------------------------------------ lock

def lock_files(cfg, cfg_path, out, cand):
    """Everything the lock covers: cfg, code (freeze list), fit / gate / selection records, predictions + sidecars."""
    import n17
    out = Path(out)
    files = [Path(cfg_path).resolve()] + [P3 / f for f in n17.freeze_list(cfg)]
    files += sorted(out.glob('fit_A*.json')) + sorted(out.glob('gate_A*.json')) + sorted(out.glob('selection*.json'))
    files += sorted(f for f in out.glob('access_*.log') if not f.name.startswith('access_lock')) + [f for f in (out / 'gate_emu_s1.json', out / 'cost.json', HERE / 'FREEZE_MANIFEST.json') if f.exists()]   # r3 (m4)
    fresh = [r for r in cfg['eval']['references'] if r['kind'] == 'fresh']   # r3 (M6): the emulator files paired with the fresh truth
    miss = missing_inputs(cfg, out, fresh, need_truth=False)
    if miss:
        (out / 'lock_pending.json').write_text(json.dumps(dict(missing=miss), indent=1))
        raise WaitForReferences(f'lock waits: {len(miss)} emulator files for the fresh-reference contrasts are missing (lock_pending.json)')
    for r in fresh:
        for P in ref_periods(cfg, r):
            for f, c in ref_emu(r, P).values():
                b, rp = emu_source(f); pv = source_provenance(b, preds=[rp])   # r2a (M02): lineage of the imported emulator file
                if not pv['ok']:
                    raise ProvenanceFailure(f'lock refused: emulator file {os.path.relpath(f, P3)} does not verify against its source: {pv["problems"]}')
                files += [f, c, b / 'LOCK.json']
    for P, _ in cfg['eval']['periods']:
        f = pred_file(out, cand, P, cfg['eval']['L'])
        if not f.exists():
            raise RuntimeError(f'lock refused: prediction missing {f.name}')
        files += [f, Path(str(f) + '.json')]
    return sorted({str(Path(f).resolve()) for f in files})


def stage_lock(cfg, cfg_path, out, cand, log):
    out = Path(out); lk = out / 'LOCK.json'
    if lk.exists():
        raise RuntimeError('LOCK.json exists: the lock is written once')
    import n17
    bad = n17.validate_lineage(cfg, out, cand)   # r2a (B01): every output and prediction must come from this run
    if bad:
        raise RuntimeError('lock refused: lineage problems: ' + '; '.join(bad))
    files = lock_files(cfg, cfg_path, out, cand)
    rec = dict(study='N17 sgle_baseline', cand=cand, created_utc=time.strftime('%F %T', time.gmtime()), host=os.uname().nodename,
               files={os.path.relpath(f, P3): sha256(f) for f in files})
    tmp = out / f'.LOCK.{os.getpid()}.tmp'; tmp.write_text(json.dumps(rec, indent=1))
    os.link(tmp, lk); os.remove(tmp)   # exclusive create: fails if another process locked first
    log(f'LOCK written: {len(files)} files, sha {sha256(lk)[:16]}')
    return sha256(lk)


def verify_lock(out):
    """(ok, lock sha, bad files). Every file must have the recorded sha256."""
    lk = Path(out) / 'LOCK.json'
    if not lk.exists():
        return False, None, ['LOCK.json missing']
    rec = json.loads(lk.read_text()); bad = [f for f, h in rec['files'].items() if not (P3 / f).is_file() or sha256(P3 / f) != h]
    return not bad, sha256(lk), bad


# ------------------------------------------------------------------------------------------------ truth after lock

def rng_root(cfg):
    """Audit 12-05 (N17-02): the study root of the RNG labels of predictions and truth (cfg eval.rng_root). A new
    independent run gets a new root; resuming a run keeps its root (the checkpoint / sidecar identity carries the label)."""
    r = cfg['eval'].get('rng_root')
    if not isinstance(r, str) or not r:
        raise RuntimeError('cfg eval.rng_root (study root of the RNG labels) must be a non-empty string')
    return r


def truth_label(cfg, lsha, P, L):
    return (rng_root(cfg), f'truth|{lsha[:16]}', f'P{P}', L)


def split_blocks(results):
    """Audit 12-05 (N17-01): (primary, reevaluation) from the per-reference results. primary = the fresh-truth reference(s)
    only; every 'existing' reference goes to the re-evaluation block. Refuses a cfg without a fresh reference."""
    prim = [R for R in results if R['kind'] == 'fresh']; reev = [R for R in results if R['kind'] == 'existing']
    if not prim or len(prim) + len(reev) != len(results):
        raise RuntimeError(f'references must contain the fresh reference and otherwise only existing ones: {[R["kind"] for R in results]}')
    return prim, reev


def stage_truth(cfg, out, log):
    dxi = import_dxi(); out = Path(out)
    ok, lsha, bad = verify_lock(out)
    if not ok:
        raise RuntimeError(f'truth refused: lock not verified {bad[:5]}')
    (out / 'truth').mkdir(exist_ok=True); ev = cfg['eval']; L = ev['L']
    for P, _ in ev['periods']:
        f = out / 'truth' / f'truth_P{P}_L{L}.npz'
        if f.exists():
            continue
        lab = truth_label(cfg, lsha, P, L); t0 = time.time()
        r = dxi.run_driven('truth', None, L, proto(cfg, P), ev['truth_chains'], ev['burn'], lab, ckpt=str(f) + '.ckpt', ckpt_min_s=600, log=log)
        dxi.savez_det(f, **r)
        Path(str(f) + '.json').write_text(json.dumps(dict(lock_sha256=lsha, rng_label=list(lab), sha256=sha256(f), seconds=time.time() - t0,
                                                          chains=ev['truth_chains'], L=L, P=P), indent=1))
        log(f'truth {f.name} ({time.time() - t0:.0f} s)')


# ------------------------------------------------------------------------------------------------ score

def _load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _strip(o):
    """JSON-safe copy of a dxi report dict."""
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def score_reference(cfg, out, cand, ref, log):
    """One reference (dict: name, kind 'fresh' | 'existing', dir, scoring_cfg, emu {name: npz pattern with {P}, {L}})."""
    dxi = import_dxi(); elig = import_eligibility(); out = Path(out); L = cfg['eval']['L']
    base = out if ref['kind'] == 'fresh' else (HERE / ref['dir']).resolve()
    scfg = json.loads((base / ref['scoring_cfg']).read_text()) if ref['kind'] == 'existing' else dict(cfg['eval']['scoring'])
    lk = json.loads((out / 'LOCK.json').read_text())['files']
    for k in ('nboot', 'n_halfsplit', 'boot_label', 'periodic', 'thresholds'):
        if k not in scfg:
            raise RuntimeError(f'scoring cfg of {ref["name"]} lacks {k}')
    res = dict(reference=ref['name'], kind=ref['kind'], base=os.path.relpath(base, P3), P={}, files={})
    Ps = ref_periods(cfg, ref)
    if ref['kind'] == 'existing':   # r2a (M02): blocking provenance check of the existing reference before any number is made
        need_p = sorted({emu_source(f)[1] for P in Ps for f, _ in ref_emu(ref, P).values() if emu_source(f)[0] == base})
        need_t = [os.path.relpath(ref_truth(cfg, out, ref, P), base) for P in Ps]
        pv = source_provenance(base, need_p, need_t); res['provenance'] = pv
        if not pv['ok']:
            raise ProvenanceFailure(f'{ref["name"]}: provenance failure {pv["problems"]}')
    for P in Ps:
        for n, (f, c) in ref_emu(ref, P).items():
            b, rp = emu_source(f)
            if b != base:   # emulator files of another study (the fresh reference): verify against their own source LOCK
                pv = source_provenance(b, [rp])
                if not pv['ok']:
                    raise ProvenanceFailure(f'{ref["name"]}: emulator {n} P{P} provenance failure {pv["problems"]}')
    lsha = sha256(out / 'LOCK.json')
    for P in ref_periods(cfg, ref):
        p = proto(cfg, P)
        if ref['kind'] == 'existing':
            pr = dxi.proto_of(scfg, P)
            if any(pr[k] != p[k] for k in ('period', 'n_periods', 'rec_every', 'burn', 'window_start', 'T_mid', 'amp', 'kind')):
                raise RuntimeError(f'{ref["name"]} P{P}: protocol differs from the prediction protocol {pr} vs {p}')
        tf = ref_truth(cfg, out, ref, P)
        if not tf.exists():   # only for references marked optional (required ones are checked before scoring)
            res['P'][str(P)] = dict(status='missing', missing=os.path.relpath(tf, P3)); log(f'  {ref["name"]} P{P}: truth MISSING (optional reference)'); continue
        if ref['kind'] == 'fresh':
            side = json.loads(Path(str(tf) + '.json').read_text())
            if side['lock_sha256'] != lsha or side['sha256'] != sha256(tf):
                raise RuntimeError(f'fresh truth {tf.name} does not belong to the current LOCK')
        res['files'][f'truth_P{P}'] = dict(path=os.path.relpath(tf, P3), sha256=sha256(tf))
        RT = dxi.Run(_load(tf), p, L, ('truth', P, L), scfg); qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w)
        tb, aux = dxi.truth_block(RT, qt, bt, scfg); h = dxi.noise_half(RT, aux, scfg, ('floor', P, L))
        tb['stationarity'] = dxi.stationarity(RT, scfg, ('truth', P, L))
        models, rep = {}, {}
        runs = {f'sgle_{cand}': pred_file(out, cand, P, L)}
        missing_emu = []
        for name, (f, cf) in ref_emu(ref, P).items():
            if not f.exists():
                missing_emu.append(os.path.relpath(f, P3)); log(f'  {ref["name"]} P{P}: {name} MISSING'); continue
            pe = dxi.proto_of(json.loads(cf.read_text()), P)
            if any(pe[k] != p[k] for k in ('period', 'n_periods', 'rec_every', 'burn', 'window_start', 'T_mid', 'amp', 'kind')):
                raise RuntimeError(f'{name} P{P}: emulator protocol differs from the prediction protocol')
            if ref['kind'] == 'fresh' and lk.get(os.path.relpath(f, P3)) != sha256(f):   # M6: must be the file locked before the truth
                raise RuntimeError(f'{name} P{P}: emulator file differs from (or is not in) the LOCK')
            runs[name] = f
        for name, f in runs.items():
            res['files'][f'{name}_P{P}'] = dict(path=os.path.relpath(f, P3), sha256=sha256(f))
            R = dxi.Run(_load(f), p, L, (name, P, L), scfg); q, b = dxi.quant(R, R.w0), dxi.quant(R, R.w)
            models[f'{name}_L{L}'], rep[name] = dxi.model_block(R, q, b, RT, qt, bt, aux, h, scfg, (name, P, L))
        # eligibility (imported unchanged): unit = reference AND model stationary
        sc = dict(P={str(P): dict(truth={str(L): tb}, models=models, small={}, baselines={})})
        el = elig.derive(_strip(sc))['P'][str(P)]
        pairs = {'steady_state': [], 'finite_window': []}
        s_name = f'sgle_{cand}'
        for name in [n for n in rep if n != s_name]:
            us, ue = el['models'][f'{s_name}_L{L}'], el['models'][f'{name}_L{L}']
            sides = ([] if us['reference_stationary'] else ['reference']) + ([] if us['model_stationary'] else ['sgle']) + ([] if ue['model_stationary'] else ['emulator'])
            fl = rep[name]['floor']
            row = dict(sgle=s_name, emulator=name, eligible=not sides, failed_sides=sides,
                       dE_m2=_strip(dxi.paired(rep[s_name]['E_m2'], rep[name]['E_m2'], fl.get('E_m2'), RT.B, rep[name]['n'])),
                       d_abs_r=_strip(dxi.paired((abs(rep[s_name]['r'][0]), np.abs(rep[s_name]['r'][1])), (abs(rep[name]['r'][0]), np.abs(rep[name]['r'][1])),
                                                 fl.get('r'), RT.B, rep[name]['n'])),
                       sign_note="statistic = sGLE - emulator (positive: sGLE farther from the reference); dxi labels 'baseline' = sGLE, 'model' = emulator")
            pairs['steady_state' if row['eligible'] else 'finite_window'].append(row)
        tm2 = np.asarray(tb['m2'], float)
        per_phase = {k: dict(m2=v['m2'], abs_log_m2_ratio=np.abs(np.log(np.asarray(v['m2'], float) / tm2)).tolist()) for k, v in models.items()}   # r3 (M1)
        res['P'][str(P)] = dict(status='scored', protocol=p, truth=_strip(dict(stationarity=tb['stationarity'], m2w=tb['m2w'], A=tb['A'], xi_valid_max=tb['xi_valid_max'], m2=tb['m2'])),
                                noise_half_split=_strip(h['half_split']), units=_strip(el['models']), missing_emulator_files=missing_emu,
                                models={k: _strip({x: v[x] for x in ('r', 'E_m2', 'E_xi', 'm2_ratio', 'stationarity', 'chains', 'noise_floor', 'floor_multiples', 'init') if x in v})
                                        for k, v in models.items()},
                                per_phase=_strip(per_phase), paired=pairs,
                                note_xi='xi / S(k) diagnostics of the sGLE are readout-dependent (continuous field, PLAN 3); r and E_m2 come from m only')
        log(f'  {ref["name"]} P{P}: truth stationary {tb["stationarity"]["passed"]}; ' +
            '; '.join(f'{k} r {v["r"]["point"]:.3f} E_m2 {v["E_m2"]["point"]:.3f} stat {v["stationarity"]["passed"]}' for k, v in models.items()))
    return res


def render(S):
    L = ['# N17 sgle_baseline score', '', f"LOCK sha256 {S['lock_sha256'][:16]}; candidate {S['cand']} ({S['selection_label']})", '']
    for block, title in (('primary', 'PRIMARY: fresh truth generated after the lock'),
                         ('reevaluation_existing_refs', 'RE-EVALUATION ON EXISTING REFERENCES (same predictions; not pooled with the primary result, not an independent replication)')):
        L += [f'# {title}', '']
        L += _render_refs(S[block])
    return '\n'.join(L) + '\n'


def _render_refs(refs):
    L = []
    for R in refs:
        L.append(f"## reference {R['reference']} ({R['kind']})")
        for P, o in R['P'].items():
            if o.get('status') == 'missing':
                L.append(f"### P = {P}: MISSING ({o['missing']})"); continue
            L.append(f"### P = {P}: truth stationary {o['truth']['stationarity']['passed']}")
            for k, v in o['models'].items():
                u = o['units'][k]
                L.append(f"- {k}: r {v['r']['point']:.4f} {v['r'].get('ci95')}, E_m2 {v['E_m2']['point']:.4f} {v['E_m2'].get('ci95')}, "
                         f"m2 ratio {v['m2_ratio']['point']}, class {u['class']} (failed sides {u['failed_sides']})")
            for cls in ('steady_state', 'finite_window'):
                for row in o['paired'][cls]:
                    L.append(f"- paired [{cls}] {row['sgle']} - {row['emulator']}: dE_m2 {row['dE_m2']['point']:.4f} {row['dE_m2'].get('ci95')}, "
                             f"d|r| {row['d_abs_r']['point']:.4f} {row['d_abs_r'].get('ci95')} (failed sides {row['failed_sides']})")
        L.append('')
    return L


def stage_score(cfg, out, cand, log):
    out = Path(out); ok, lsha, bad = verify_lock(out)
    if not ok:
        raise RuntimeError(f'score refused: lock not verified {bad[:5]}')
    sel = json.loads((out / 'selection.json').read_text())
    S = dict(study='N17 sgle_baseline', cand=cand, selection_label=sel['label'], lock_sha256=lsha,
             note='post hoc baseline; scored with the frozen dxi functions; eligibility from driven_addons/eligibility.py')
    req = [r for r in cfg['eval']['references'] if r.get('required', True)]
    miss = missing_inputs(cfg, out, req)
    if miss:   # r3 (M5): explicit, and the stage waits (launcher retries) instead of skipping silently
        (out / 'score_pending.json').write_text(json.dumps(dict(missing=miss, time_utc=time.strftime('%F %T', time.gmtime())), indent=1))
        raise WaitForReferences(f'score waits: {len(miss)} required reference files are missing (score_pending.json)')
    S['missing_optional'] = missing_inputs(cfg, out, [r for r in cfg['eval']['references'] if not r.get('required', True)])
    results = []
    try:
        for ref in cfg['eval']['references']:
            results.append(score_reference(cfg, out, cand, ref, log))
    except ProvenanceFailure as e:   # r2a (M02): no paired result from an unverified reference; explicit record, job stops
        (out / 'score_provenance.json').write_text(json.dumps(dict(error=str(e), time_utc=time.strftime('%F %T', time.gmtime())), indent=1))
        raise
    S['primary'], S['reevaluation_existing_refs'] = split_blocks(results)   # audit 12-05 (N17-01)
    S['blocks_note'] = ('primary = the fresh truth generated after the lock (the only result of this study); '
                        'reevaluation_existing_refs = re-evaluation of the same predictions on pre-existing N12 / N8 truths, '
                        'reported separately, never pooled with the primary result and never described as an independent replication')
    S['interpretation'] = ('the fresh and the existing references score the SAME sGLE predictions: they are not independent '
                           'repetitions of the model; nominal 95% intervals across P / references / candidates are descriptive, '
                           'not a family-wise test; if the small-system gate, optimiser convergence or sampler mixing of the '
                           'chosen model is unresolved, a poor large-system result is not evidence that a well-fitted sGLE fails')
    sel = json.loads((out / 'selection.json').read_text()); S['fit_convergence'] = (sel.get('convergence') or {}).get(cand)
    import n17
    S['lineage'] = n17.stamp(cfg, [out / 'LOCK.json'])
    (out / 'score.json').write_text(json.dumps(S, indent=1)); (out / 'score.md').write_text(render(S))
    log('score written')
    return S
