"""backbone_nn_c12 post-processing (CPU, NAS, AFTER lock and score; reads the reference like the score stage).

  python -B nc_post.py --task nc1|nc2 [--nboot N]          (--cfg / --out override the task table, tests)

Gates (nothing is computed or written if one fails; same idea as G1 phase_metrics_gated.py):
  1. code: FREEZE_MANIFEST.json of this study verifies (freeze.check(); it lists this file, the G1 phase_metrics.py and
     every reused G1 / frozen file; public release: a mismatch is a warning, not a refusal). --unfrozen skips this gate
     (tests only; recorded in the result).
  2. binding: per base, the score's frozen-point gate passed (frozen_point_reproduction.passed: the existing methods'
     points reproduce the existing score within 1e-9; smoke configs only record it), and score_i9.json.our_lock.lock_sha256 == sha256(base/LOCK.json), score.external_lock.sha ==
     sha256(ext/LOCK.json), score.external_truth_manifest.manifest_sha256 == sha256(ext/truth/TRUTH_MANIFEST.json); our
     lock and the external lock + truth manifest verify (h2hlib.lock); predictions are read through lock.Locked only.
  3. inputs are hashed again after the computation; any change -> refusal, nothing written.
Result: <base>/nc_post.json, published atomically (temporary file + link; never overwritten). A re-run with exactly the
same inputs (score / lock / truth-manifest hashes, freeze manifest, nboot, seed, schema) reports 'already complete' (rc 0);
anything else is refused and the existing file kept. Production (no --unfrozen, default nboot) also requires
mlb.binding_problems == []. --unfrozen / --nboot (tests) need --out outside OUT_nc1/2 and write nc_post.smoke.json.
If no base is locked because every unit has a verified training-failure marker, OUT/i9/nc_post.json records
status 'all units training failed' (rc 0). Base = OUT/i9 (or OUT/subsets/<f>/i9
when a unit failed, PLAN.md 7.2).

Contents (definitions fixed before any result; PLAN.md section 5):
  E_m2 paired contrasts, every protocol and size of the score (all ten protocols):
     E_m2 = proto.errors 'E_m2' (mean over ALL record times of |log m2_method(t) - log m2_ref(t)|; = E_m2_full_record,
     the estimand of main-text tab:protocol). Point values must equal the score's summary points (|diff| <= 1e-12).
     D_E_emu(u)  = E_m2(u) - E_m2(emulator unit with the same model seed: emu, emu_s2, emu_s3)   (negative: MPNN closer)
     D_E_fss(u)  = E_m2(u) - E_m2(fss_t)                                                         (fss_t deterministic)
     bootstrap nboot replicates, RandomState(SEED): per replicate ONE stratified resample of the reference chains shared
     by all methods, an independent stratified resample of each rollout method's chains (h2hlib.score.strat_resample);
     interval = point +- 1.96 SD (h2hlib.score.paired_ci), as in the score.
  Loop-area paired contrasts, every periodic protocol (hyst P = 200, hystslow P = 400; L = 128):
     window W, reference test and method stationarity are READ from the score's cycles report (not re-tested);
     r = A_method / A_ref - 1 (window-mean <m^2> loop area, proto.cycle_areas); point must equal the score's rel_A_m.
     D_r_emu(u) = |r_u| - |r_emu(same seed)|, D_r_fss(u) = |r_u| - |r_fss_t|, on the same reference resamples; available
     only if the reference and both methods are periodic-stationary on W (else 'not available', unit stays in the
     denominator). On hyst the official D_r_emu is the score's primaries '<u>_vs_<emu>' (frozen mlb); the value here
     has the same point and a different resample stream (diagnostic cross-check).
  E_m2_phase (periodic protocols): G1 phase_metrics.compute unchanged (phase curve on the fixed window, bootstrap, noise
     floor, class steady_state / finite_window), written into this result instead of phase_metrics.json.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / 'backbone_j2_potts'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(G1))
import bjplib  # noqa: E402

SEED = 20261209
SCHEMA = 'nc12_post_v1'
RESULT = 'nc_post.json'
TASKS = {'nc1': ('cfg_nc1.json', 'OUT_nc1'), 'nc2': ('cfg_nc2.json', 'OUT_nc2')}


class Refused(SystemExit):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def emu_of(seed):
    return 'emu' if int(seed) == 1 else f'emu_s{int(seed)}'


def input_hashes(base, ext):
    sp = base / 'score_i9.json'; tm = ext / 'truth' / 'TRUTH_MANIFEST.json'
    return dict(score_file=str(sp), score_sha256=sha(sp), our_lock_sha256=sha(base / 'LOCK.json'), external_run=str(ext),
                external_lock_sha256=sha(ext / 'LOCK.json'), truth_manifest_sha256=sha(tm) if tm.exists() else None)


def gate_binding(h, allow_ext=False):
    sc = json.loads(Path(h['score_file']).read_text()); bad = []
    if (sc.get('our_lock') or {}).get('lock_sha256') != h['our_lock_sha256']:
        bad.append('score.our_lock.lock_sha256 != sha256(our LOCK.json)')
    if not (sc.get('our_lock') or {}).get('ok'):
        bad.append('score.our_lock.ok is false')
    if not allow_ext:
        if (sc.get('external_lock') or {}).get('sha') != h['external_lock_sha256']:
            bad.append('score.external_lock.sha != sha256(external LOCK.json)')
        if (sc.get('external_truth_manifest') or {}).get('manifest_sha256') != h['truth_manifest_sha256']:
            bad.append('score.external_truth_manifest.manifest_sha256 != sha256(TRUTH_MANIFEST.json)')
    if bad:
        raise Refused('refused: ' + '; '.join(bad))
    return sc


def _boot_ci(point, boots):
    from h2hlib.score import paired_ci
    lo, hi, sd = paired_ci(point, boots)
    return dict(point=point, ci95=None if lo is None else [lo, hi], sd=sd)


def e_m2_contrasts(p, key, t, K, Q, units, Tc, nb, rs, summary):
    """Paired E_m2 contrasts of one protocol / size (definitions in the module docstring)."""
    import proto
    m2t = (t['m'] ** 2); ect = t['ec']; T = t['T']; B = m2t.shape[1]
    M2 = {n: k['m'] ** 2 for n, k in K.items()}; EC = {n: k['ec'] for n, k in K.items()}

    def E(ti, idx):
        a, b = m2t[:, ti].mean(1), ect[:, ti].mean(1)
        r = {n: proto.errors(p, T, M2[n][:, idx[n]].mean(1), EC[n][:, idx[n]].mean(1), a, b, Tc)['E_m2'] for n in K}
        r.update({n: proto.errors(p, T, q['m2'], q['ec'], a, b, Tc)['E_m2'] for n, q in Q.items()}); return r
    pt = E(np.arange(B), {n: np.arange(M2[n].shape[1]) for n in K})
    dev = {n: abs(pt[n] - ((summary.get(n) or {}).get('E_m2') or {}).get('point', float('nan'))) for n in pt}
    bad = {n: d for n, d in dev.items() if not d <= 1e-12}
    if bad:
        raise RuntimeError(f'{key}: E_m2 points differ from the score summary: {bad}')
    bs = [E(strat_resample(rs, B), {n: strat_resample(rs, M2[n].shape[1]) for n in K}) for _ in range(nb)]
    out = dict(E_m2={n: pt[n] for n in pt}, E_m2_point_max_abs_dev_from_score=max(dev.values()), units={})
    for u, j in units.items():
        e = emu_of(j); d = {}
        if u in pt and e in pt:
            d['D_E_emu'] = dict(_boot_ci(pt[u] - pt[e], [b[u] - b[e] for b in bs]), emulator_unit=e)
        else:
            d['D_E_emu'] = dict(point=None, status='not available (unit or emulator prediction missing)', emulator_unit=e)
        d['D_E_fss'] = _boot_ci(pt[u] - pt['fss_t'], [b[u] - b['fss_t'] for b in bs]) if u in pt else dict(point=None, status='not available')
        out['units'][u] = d
    return out


def r_contrasts(p, key, t, K, Q, units, cyc, nb, rs):
    """Paired loop-area contrasts of one periodic protocol / size, gated by the score's stationarity verdicts."""
    import proto
    ts, T = t['t'], t['T']; meth = cyc.get('methods') or {}
    truth_ok = bool((cyc.get('truth_test') or {}).get('passed')); W = cyc.get('pilot_window')
    out = dict(window=W, reference_stationary=truth_ok, comparison=cyc.get('comparison'), units={})
    stat = {n: bool(((meth.get(n) or {}).get('stationary_test') or {}).get('passed')) for n in list(K) + list(Q)}
    if not truth_ok or W is None:
        for u, j in units.items():
            out['units'][u] = dict(D_r_emu=dict(point=None, status='not available: reference not periodic-stationary on the window', emulator_unit=emu_of(j)),
                                   D_r_fss=dict(point=None, status='not available: reference not periodic-stationary on the window'))
        return out
    B = t['m'].shape[1]
    win = lambda m2: proto.cycle_areas(ts, T, m2, p)[W].mean()
    ok = [n for n in list(K) + list(Q) if stat[n]]
    a0 = win((t['m'] ** 2).mean(1))
    curve = lambda n, idx=None: ((K[n]['m'][:, idx] if idx is not None else K[n]['m']) ** 2).mean(1) if n in K else Q[n]['m2']
    pt = {n: win(curve(n)) / a0 - 1 for n in ok}
    for n in ok:
        rr = (meth.get(n) or {}).get('rel_A_m')
        if rr is None or abs(rr - pt[n]) > 1e-12:
            raise RuntimeError(f'{key}: r of {n} differs from the score ({rr} vs {pt[n]})')
    bs = []
    for _ in range(nb):
        i = strat_resample(rs, B); at = win((t['m'][:, i] ** 2).mean(1))
        bs.append({n: (win(curve(n, strat_resample(rs, K[n]['m'].shape[1]))) if n in K else win(curve(n))) / at - 1 for n in ok})
    out['r'] = pt; out['stationary'] = stat
    for u, j in units.items():
        e = emu_of(j); d = {}
        for name, b2 in (('D_r_emu', e), ('D_r_fss', 'fss_t')):
            if u in ok and b2 in ok:
                d[name] = _boot_ci(abs(pt[u]) - abs(pt[b2]), [abs(x[u]) - abs(x[b2]) for x in bs])
            else:
                why = [x for x in (u, b2) if x not in ok]
                d[name] = dict(point=None, status=f'not available: not periodic-stationary on the window: {why}')
            if name == 'D_r_emu':
                d[name]['emulator_unit'] = e
        out['units'][u] = d
    return out


def strat_resample(rs, n):
    from h2hlib.score import strat_resample as sr
    return sr(rs, n)


def _redirected(base, target):
    class _P(type(Path())):
        def __truediv__(self, k):
            return Path(target) if k == 'phase_metrics.json' else Path(str(self)) / k
    return _P(str(base))


def compute(base, cfg, ext, units, nb, allow_ext=False, scratch=None):
    import phase_metrics   # G1 (frozen with G1's analysis manifest; hashed in our FREEZE_MANIFEST)
    from h2hlib import lock
    v = lock.verify(base / 'LOCK.json', base); badk = {k: v[k] for k in lock.PREFLIGHT_KEYS if v[k]}
    if badk:
        raise Refused(f'refused: {base}: our lock does not verify: {badk}')
    ve = lock.verify(ext / 'LOCK.json', ext); tm = lock.verify_truth_manifest(ext, ve['lock_sha256'])
    if not (ve['ok'] and tm['ok']) and not allow_ext:
        raise Refused(f'refused: {ext}: external lock / truth manifest do not verify')
    h0 = input_hashes(base, ext); sc = gate_binding(h0, allow_ext)
    fg = sc.get('frozen_point_reproduction') or {}
    if not fg.get('passed') and not allow_ext:   # audit m2: the comparators' points must reproduce the existing score (tol 1e-9)
        raise Refused(f'refused: the score\'s frozen-point reproduction gate did not pass: {fg}')
    Pe = lock.Locked(ext / 'LOCK.json', ext); Po = lock.Locked(base / 'LOCK.json', base); ec = json.loads((ext / 'cfg_effective.json').read_text())
    ev = dict(ec['eval'], **(cfg.get('i9_eval_override') or {}))
    Tc = Pe.json('pred/classical_info.json')['gpfss']['Tc']
    names = [p['name'] for p in ec['protocols'] if not cfg.get('i9_protocols') or p['name'] in cfg['i9_protocols']]
    import proto
    rs = np.random.RandomState(SEED); res = dict(protocols={}); truth_read = {}
    emus = sorted({emu_of(j) for j in units.values()})
    for p in ec['protocols']:
        if p['name'] not in names:
            continue
        for L in proto.sizes_of(p, ev):
            key = f"{p['name']}_L{L}"; tf = ext / 'truth' / f'truth_{key}.npz'; truth_read[str(tf)] = sha(tf)
            t = dict(np.load(tf))
            K = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in emus}
            K.update({u: Po.npz(f'pred/{u}_{key}.npz') for u in units if f'pred/{u}_{key}.npz' in Po.rec['predictions']})
            Q = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in ('fss_t',)}
            entry = dict(L=L, kind=p['kind'], e_m2=e_m2_contrasts(p, key, t, K, Q, units, Tc, nb, rs, sc['protocols'][key]['summary']))
            if p['kind'] == 'periodic' and (sc['protocols'][key].get('cycles')):
                entry['loop_area'] = r_contrasts(p, key, t, K, Q, units, sc['protocols'][key]['cycles'], nb, rs)
                if key == f"{ec['primary']['protocol']}_L{ec['primary']['L']}":
                    entry['loop_area']['official_primaries'] = {u: (sc['primaries'].get(f'{u}_vs_{emu_of(j)}') or {}).get('primary') for u, j in units.items()}
            res['protocols'][key] = entry
    tmp = Path(scratch or Path(str(base)).parent) / f'.nc_post_phase_{os.getpid()}.json'   # outside the locked base
    try:
        res['phase'] = phase_metrics.compute(_redirected(base, tmp), cfg, ext, list(units), nb, allow_ext)
    finally:
        if tmp.exists():
            tmp.unlink()
    h1 = input_hashes(base, ext)
    if h1 != h0 or any(sha(f) != h for f, h in truth_read.items()):
        raise Refused('refused: inputs changed during the computation')
    res['score_frozen_point_gate'] = fg
    res['provenance'] = dict(inputs=h0, truth_files=truth_read, seed=SEED, nboot=nb, utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                             python=platform.python_version(), numpy=np.__version__)
    return res


def bases(cfg_path, out):
    import phase_metrics
    return phase_metrics.bases('j2', cfg_path, out)


def production_binding(base, cfg, sc):
    """Audit M4: the frozen scorer's full binding check (mlb.binding_problems: score schema / task, our lock, external
    lock and truth manifest, external score, scorer code, effective config, units, frozen-point gate) must be clean."""
    import mlb
    bad = mlb.binding_problems(cfg, Path(str(base)).parent, 'i9', None, sc)
    if bad:
        raise Refused('refused: score binding (mlb.binding_problems): ' + '; '.join(bad[:5]))


def same_inputs(old, base, ext, code, nb):
    """An existing result may be reused (idempotent re-run) only if it was computed from exactly the current inputs."""
    pv = old.get('provenance') or {}
    return (old.get('schema') == SCHEMA and pv.get('inputs') == input_hashes(base, ext) and pv.get('seed') == SEED
            and pv.get('nboot') == nb and old.get('code_gate') == (code or 'SKIPPED (--unfrozen, tests only)'))


def publish(dest, rec):
    """Audit M3: write a temporary file next to dest, then publish it with os.link (fails if dest exists; a reader never
    sees a half-written result); the temporary file is removed in every case."""
    tmp = dest.with_name(f'.{dest.name}.tmp.{os.getpid()}')
    try:
        tmp.write_text(json.dumps(rec, indent=1, default=float)); os.link(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def all_failed(cfg_path, out):
    """True iff every planned unit has a VERIFIED training-failure marker (j2_mlb.training_failed: bound to the build
    identity), i.e. there is legitimately nothing to lock or score (PLAN.md 7.2)."""
    import j2_mlb
    import mlb
    eff = Path(out) / 'cfg_effective.json'
    if not eff.exists():
        return False
    c = json.loads(eff.read_text()); k = c['i9_contract_seed']
    return all(j2_mlb.training_failed(mlb, c, Path(out), k, m) for m in mlb.methods(c))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task'); ap.add_argument('--cfg'); ap.add_argument('--out'); ap.add_argument('--nboot', type=int)
    ap.add_argument('--unfrozen', action='store_true', help='tests only: skip the FREEZE_MANIFEST gate; needs --out outside the task '
                    'outputs and writes nc_post.smoke.json')
    a = ap.parse_args(argv)
    cfgp, outp = TASKS.get(a.task, (None, None))
    if not (a.cfg or cfgp) or not (a.out or outp):
        raise SystemExit('use --task nc1|nc2 or --cfg and --out')
    cfg_path = Path(a.cfg).resolve() if a.cfg else HERE / cfgp; out = Path(a.out).resolve() if a.out else HERE / outp
    smoke = a.unfrozen or a.nboot is not None
    # Audit M4: relaxed runs (--unfrozen, a non-default --nboot) never write the production result name, never into a task output
    if smoke and (not a.out or out in {(HERE / o).resolve() for _, o in TASKS.values()}):
        raise Refused('refused: --unfrozen / --nboot are for tests: give --out outside OUT_nc1 / OUT_nc2')
    name = 'nc_post.smoke.json' if smoke else RESULT
    code = None
    if not a.unfrozen:
        import nc_freeze as freeze
        bad = freeze.check()
        if bad:   # public release: code / config hashes are reported, not enforced
            print('warning: FREEZE_MANIFEST.json does not verify (not enforced): ' + '; '.join(bad[:5]), file=sys.stderr, flush=True)
        code = dict(freeze_manifest_sha256=sha(freeze.MANIFEST)) if freeze.MANIFEST.exists() else 'not verified (FREEZE_MANIFEST.json missing)'
    bjplib.use_mlb()
    bs = bases(cfg_path, out)
    if not bs:
        if all_failed(cfg_path, out):   # Audit B2: every unit failed (verified markers): an explicit result, rc 0
            dest = out / 'i9' / name; dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                publish(dest, dict(schema=SCHEMA, status='all units training failed', code_gate=code or 'SKIPPED (--unfrozen, tests only)',
                                   protocols={}, phase={'protocols': {}}, provenance=dict(inputs=None, seed=SEED, nboot=None)))
            print('all units training failed (verified markers):', dest, flush=True); return 0
        raise Refused('refused: no locked output found (and not every unit has a verified training-failure marker)')
    for base, cfg, ext, us in bs:
        dest = base / name
        units = {u: int(u.rsplit('_s', 1)[1]) for u in us}
        nb = a.nboot or int(cfg.get('nboot_i9', 1000))
        allow = bool(cfg.get('smoke_allow_external_integrity_failure'))
        if dest.exists():   # Audit M3: idempotent re-run; a different or unreadable existing result is kept and refused
            try:
                old = json.loads(dest.read_text())
            except ValueError:
                raise Refused(f'refused: {dest} exists and is not valid JSON (kept for inspection)')
            if same_inputs(old, base, ext, code, nb):
                print('already complete (same inputs):', dest, flush=True); continue
            raise Refused(f'refused: {dest} exists with different inputs (never overwritten)')
        if not smoke:
            production_binding(base, cfg, json.loads((base / 'score_i9.json').read_text()))
        r = compute(base, cfg, ext, units, nb, allow)
        r.update(schema=SCHEMA, definition=__doc__.split('Contents')[1].strip(), code_gate=code or 'SKIPPED (--unfrozen, tests only)',
                 cfg_sha256=sha(base.parent / 'cfg_effective.json') if (base.parent / 'cfg_effective.json').exists() else None, argv=sys.argv)
        publish(dest, r)
        print('wrote', dest, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
