"""rf_match_j2 post-processing (CPU, NAS, AFTER lock and score; reads the reference like the score stage).

  python -B rf_post.py --task <arm><k>[_p400] [--nboot N]          (--cfg / --out override the task table, tests)

Gates (nothing is computed or written if one fails; as backbone_nn_c12/nc_post.py):
  1. code: FREEZE_MANIFEST.json of this study verifies (rf_freeze.check()); public release: a mismatch is a warning, not a
     refusal. --unfrozen skips it (tests only; recorded).
  2. binding, our output: score_i9.json.our_lock.lock_sha256 == sha256(OUT/i9/LOCK.json); score.external_lock.sha ==
     sha256(ext/LOCK.json); score.external_truth_manifest.manifest_sha256 == sha256(ext/truth/TRUTH_MANIFEST.json); our lock
     and the external lock + truth manifest verify (h2hlib.lock); predictions are read through lock.Locked only.
  3. binding, radius-7 reference (G1 output, cfg rf.ref_mpnn7.base): its lock verifies; its score_i9.json is bound to that
     lock (our_lock.lock_sha256) and to the SAME external lock and truth manifest as ours (same reference chains).
  3b. (audit m1) the reference score uses the same pilot window as ours for every scored periodic protocol (checked
     before any computation).
  4. our score's frozen-point gate passed (frozen_point_reproduction.passed: the existing methods' points reproduce the
     external score within 1e-9); smoke configs (smoke_allow_external_integrity_failure) are exempt and say so.
  5. inputs (both score files, all three locks, the truth manifest, every truth file read) are hashed again after the
     computation; any change -> refusal, nothing written.
Result: OUT/i9/rf_post.json, one per locked base (subsets after a failed unit, PLAN.md 7.2: OUT/subsets/<alias>/i9).
  Publication is atomic (temporary file in the same folder, then os.link, which fails if the name exists). A second run
  over an existing result returns 0 ('already complete') iff the stored provenance inputs, code gate, nboot and schema
  equal the current ones; otherwise it is refused and the file kept (never overwritten).
  --unfrozen or --nboot (tests only) write rf_post.smoke.json and need explicit --cfg / --out (never a production output).
  If no base is locked because EVERY unit of the task failed to train (verified TRAINING_FAILED markers, G1 rule), the
  result is OUT/i9/rf_post.json with status 'all units training failed' (the units stay in the summary's denominator).

Definitions (fixed before any result; PLAN.md section 5). For every periodic protocol / size of our score:
  units      u = <alias>_s<j> of this task; references with the SAME model seed j:
               emu  = the AR4-RF5 emulator unit of the protocol run (emu, emu_s2, emu_s3)            ('ref_emu')
               mp7  = the G1 radius-7 MPNN unit j<k>mpnn_s<j> (backbone_j2_potts/OUT_j2_s<k>/i9)      ('ref_mpnn7')
  r          = A_method / A_ref - 1 on the score's pilot window (proto.cycle_areas; window-mean <m^2> loop area). Point
               values must equal the score's rel_A_m (ours and emu: our score; mp7: G1's score), |diff| <= 1e-12.
  point      every point value is computed on the unindexed chain arrays, as the score and G1 phase_metrics (r4).
  stationary reference: our score's truth_test; method verdicts: our score (u, emu), G1's score (mp7). The G1 and our
               truth verdicts are both recorded (agreement flag); r contrasts need our truth verdict.
  D_r(u, ref)    = |r_u| - |r_ref|, available only if the reference chains and both methods are periodic-stationary on
               the window (else 'not available'; the unit stays in the denominator).
  E_m2_phase     = mean over phases of |log c_method(phi) - log c_ref(phi)|, c = phase curve on the fixed window
               (cycles window_start .. n_periods - 1), G1 phase_metrics.curve / e_phase unchanged.
  D_Eph(u, ref)  = E_m2_phase(u) - E_m2_phase(ref); class steady_state if the reference and both methods are
               periodic-stationary on the window, else finite_window (always reported, with the class).
  Sign convention: D > 0 means the NEW unit is FARTHER from the reference chains than the comparison unit.
  bootstrap  nboot replicates, RandomState(SEED): per replicate ONE stratified resample of the reference chains shared by
             all methods and an independent stratified resample of each rollout method's chains (h2hlib.score.
             strat_resample); interval = point +- 1.96 SD (h2hlib.score.paired_ci).
  phase      G1 phase_metrics.compute unchanged for our units (E_m2_phase with interval, noise floor, class).
  mp7 check  the mp7 E_m2_phase points must equal G1's phase_metrics_v2.json values (|diff| <= 1e-12) when that file exists.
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
sys.path.insert(0, str(HERE))
import rflib  # noqa: E402
import bjplib  # noqa: E402

SEED = 20261210
SCHEMA = 'rf_match_post_v1'
RESULT = 'rf_post.json'


class Refused(SystemExit):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def emu_of(j):
    return 'emu' if int(j) == 1 else f'emu_s{int(j)}'


def tasks():
    import rq
    return rq.TASKS


def rpath(p):
    return (Path(p) if Path(p).is_absolute() else bjplib.MLB / p).resolve()


def input_hashes(base, ext, ref_base):
    sp = base / 'score_i9.json'; tm = ext / 'truth' / 'TRUTH_MANIFEST.json'; gp = ref_base / 'score_i9.json'
    return dict(score_file=str(sp), score_sha256=sha(sp), our_lock_sha256=sha(base / 'LOCK.json'), external_run=str(ext),
                external_lock_sha256=sha(ext / 'LOCK.json'), truth_manifest_sha256=sha(tm) if tm.exists() else None,
                ref_base=str(ref_base), ref_score_sha256=sha(gp), ref_lock_sha256=sha(ref_base / 'LOCK.json'))


def gate_binding(h, allow_ext=False):
    """(our score, reference score) after the binding checks of the module docstring (gates 2 and 3)."""
    sc = json.loads(Path(h['score_file']).read_text()); g = json.loads((Path(h['ref_base']) / 'score_i9.json').read_text()); bad = []
    if (sc.get('our_lock') or {}).get('lock_sha256') != h['our_lock_sha256'] or not (sc.get('our_lock') or {}).get('ok'):
        bad.append('score.our_lock does not match / verify our LOCK.json')
    if (g.get('our_lock') or {}).get('lock_sha256') != h['ref_lock_sha256'] or not (g.get('our_lock') or {}).get('ok'):
        bad.append('reference score.our_lock does not match / verify the reference LOCK.json')
    if (g.get('external_lock') or {}).get('sha') != (sc.get('external_lock') or {}).get('sha'):
        bad.append('the reference output was scored against another external lock')
    if (g.get('external_truth_manifest') or {}).get('manifest_sha256') != (sc.get('external_truth_manifest') or {}).get('manifest_sha256'):
        bad.append('the reference output was scored against another truth manifest')
    if not allow_ext:
        if (sc.get('external_lock') or {}).get('sha') != h['external_lock_sha256']:
            bad.append('score.external_lock.sha != sha256(external LOCK.json)')
        if (sc.get('external_truth_manifest') or {}).get('manifest_sha256') != h['truth_manifest_sha256']:
            bad.append('score.external_truth_manifest.manifest_sha256 != sha256(TRUTH_MANIFEST.json)')
    if bad:
        raise Refused('refused: ' + '; '.join(bad))
    return sc, g


def _ci(point, boots):
    from h2hlib.score import paired_ci
    lo, hi, sd = paired_ci(point, boots)
    return dict(point=point, ci95=None if lo is None else [lo, hi], sd=sd)


def window_problems(sc, gsc, cfg):
    """Audit m1, checked BEFORE any computation: for every periodic protocol of our score that this task scores, the
    radius-7 reference score must use the same pilot window (r of mp7 comes from G1's score, the window from ours)."""
    bad = []
    for key, e in (sc.get('protocols') or {}).items():
        c = e.get('cycles')
        if not c or (cfg.get('i9_protocols') and key.rsplit('_L', 1)[0] not in cfg['i9_protocols']):
            continue
        g = ((gsc.get('protocols') or {}).get(key) or {}).get('cycles')
        if g is None:
            bad.append(f'{key}: missing in the reference score')
        elif g.get('pilot_window') != c.get('pilot_window'):
            bad.append(f"{key}: pilot window {c.get('pilot_window')} (ours) vs {g.get('pilot_window')} (reference)")
    return bad


def contrasts(p, key, t, M, units, refs, cyc, gcyc, nb, rs):
    """r, E_m2_phase and their paired contrasts for one periodic protocol / size (module docstring).
    M: {name: per-chain m [nrec, B]} for our units, emu units and mp7 units; refs: {unit: {'emu': name, 'mp7': name}}."""
    import phase_metrics as PM   # G1 (curve, e_phase unchanged)
    import proto
    from h2hlib.score import strat_resample
    ts, T = t['t'], t['T']; B = t['m'].shape[1]; m2t = t['m'] ** 2
    W = cyc.get('pilot_window'); truth_ok = bool((cyc.get('truth_test') or {}).get('passed'))
    if gcyc and gcyc.get('pilot_window') != W:
        raise RuntimeError(f'{key}: pilot window differs from the reference score ({W} vs {gcyc.get("pilot_window")})')
    Wph = list(range(int(p['window_start']), int(p['n_periods'])))
    mine = cyc.get('methods') or {}; theirs = gcyc.get('methods') or {}
    mp7 = {r['mp7'] for r in refs.values()}
    verdict = {n: bool((((theirs if n in mp7 else mine).get(n) or {}).get('stationary_test') or {}).get('passed')) for n in M}
    src_r = {n: ((theirs if n in mp7 else mine).get(n) or {}).get('rel_A_m') for n in M}
    M2 = {n: x ** 2 for n, x in M.items()}
    win = (lambda y: proto.cycle_areas(ts, T, y, p)[W].mean()) if W is not None else None
    ph = lambda y: PM.curve(ts, y, p, Wph)    # record times (as phase_metrics.compute)

    # Point estimates (ti / idx None) average the UNINDEXED C-ordered arrays, exactly as the score (proto.cycles_report:
    # (m ** 2).mean(1)) and G1 phase_metrics.compute (x.mean(1)) do. Indexing with arange(B) would give an F-ordered copy
    # whose axis-1 float32 mean is a sequential sum instead of numpy's pairwise sum: the same numbers to ~1e-7, not
    # bit-identical, so the 1e-12 checks below would fail (PLAN.md section 13, r4). Bootstrap replicates are unchanged.
    def stats(ti, idx):
        mt = (m2t if ti is None else m2t[:, ti]).mean(1); cref = ph(mt); a0 = win(mt) if (truth_ok and win) else None; r = {}; e = {}
        for n in M2:
            y = (M2[n] if idx is None else M2[n][:, idx[n]]).mean(1)
            e[n] = PM.e_phase(ph(y), cref)
            r[n] = (win(y) / a0 - 1) if a0 is not None else None
        return r, e
    r0, e0 = stats(None, None)
    if truth_ok and W is not None:
        for n in M:
            if verdict[n] and (src_r[n] is None or abs(src_r[n] - r0[n]) > 1e-12):
                raise RuntimeError(f'{key}: r of {n} differs from its score ({src_r[n]} vs {r0[n]})')
    bs = [stats(strat_resample(rs, B), {n: strat_resample(rs, M2[n].shape[1]) for n in M2}) for _ in range(nb)]
    out = dict(window_r=W, window_phase=Wph, reference_stationary=truth_ok,
               reference_stationary_g1=bool((gcyc.get('truth_test') or {}).get('passed')),
               stationary=verdict, verdict_source={n: ('G1 score' if n in mp7 else 'our score') for n in M},
               r={n: r0[n] for n in M}, E_m2_phase={n: _ci(e0[n], [b[1][n] for b in bs]) for n in M}, units={})
    out['reference_verdict_agreement'] = out['reference_stationary'] == out['reference_stationary_g1']
    for u, rr in refs.items():
        d = {}
        for tag, n in rr.items():
            if n not in M:
                d[f'D_r_{tag}'] = dict(point=None, status=f'not available: prediction of {n} missing', ref_unit=n)
                d[f'D_Eph_{tag}'] = dict(point=None, status=f'not available: prediction of {n} missing', ref_unit=n)
                continue
            ok = truth_ok and W is not None and verdict.get(u) and verdict[n]
            if ok:
                d[f'D_r_{tag}'] = dict(_ci(abs(r0[u]) - abs(r0[n]), [abs(b[0][u]) - abs(b[0][n]) for b in bs]), ref_unit=n)
            else:
                why = 'reference chains' if not truth_ok else [x for x in (u, n) if not verdict.get(x)]
                d[f'D_r_{tag}'] = dict(point=None, status=f'not available: not periodic-stationary on the window: {why}', ref_unit=n)
            d[f'D_Eph_{tag}'] = dict(_ci(e0[u] - e0[n], [b[1][u] - b[1][n] for b in bs]), ref_unit=n,
                                     **{'class': 'steady_state' if (truth_ok and verdict.get(u) and verdict[n]) else 'finite_window'})
        out['units'][u] = d
    return out


def _redirected(base, target):
    class _P(type(Path())):
        def __truediv__(self, k):
            return Path(target) if k == 'phase_metrics.json' else Path(str(self)) / k
    return _P(str(base))


def compute(base, cfg, ext, units, nb, allow_ext=False, scratch=None):
    import phase_metrics   # G1 (frozen with G1's analysis manifest; hashed in our FREEZE_MANIFEST)
    import proto
    from h2hlib import lock
    rf = cfg['rf']; k = int(cfg['i9_contract_seed']); ref_base = rpath(rf['ref_mpnn7']['base']); alias7 = rf['ref_mpnn7']['alias']
    v = lock.verify(base / 'LOCK.json', base); badk = {kk: v[kk] for kk in lock.PREFLIGHT_KEYS if v[kk]}
    if badk:
        raise Refused(f'refused: {base}: our lock does not verify: {badk}')
    vg = lock.verify(ref_base / 'LOCK.json', ref_base); badg = {kk: vg[kk] for kk in lock.PREFLIGHT_KEYS if vg[kk]}
    if badg:
        raise Refused(f'refused: {ref_base}: the reference lock does not verify: {badg}')
    ve = lock.verify(ext / 'LOCK.json', ext); tm = lock.verify_truth_manifest(ext, ve['lock_sha256'])
    if not (ve['ok'] and tm['ok']) and not allow_ext:
        raise Refused(f'refused: {ext}: external lock / truth manifest do not verify')
    h0 = input_hashes(base, ext, ref_base); sc, gsc = gate_binding(h0, allow_ext)
    wbad = window_problems(sc, gsc, cfg)
    if wbad:
        raise Refused('refused: the radius-7 reference was scored on other windows: ' + '; '.join(wbad))
    fg = sc.get('frozen_point_reproduction') or {}
    if not fg.get('passed') and not allow_ext:
        raise Refused(f'refused: {base}: the score\'s frozen-point gate did not pass: {fg}')
    Pe = lock.Locked(ext / 'LOCK.json', ext); Po = lock.Locked(base / 'LOCK.json', base); Pg = lock.Locked(ref_base / 'LOCK.json', ref_base)
    ec = json.loads((ext / 'cfg_effective.json').read_text()); ev = dict(ec['eval'], **(cfg.get('i9_eval_override') or {}))
    names = [p['name'] for p in ec['protocols'] if not cfg.get('i9_protocols') or p['name'] in cfg['i9_protocols']]
    refs = {u: dict(emu=emu_of(j), mp7=f'{alias7}_s{j}') for u, j in units.items()}
    rs = np.random.RandomState(SEED); res = dict(protocols={}, refs=refs); truth_read = {}
    g1_phase = {}
    gp = ref_base / 'phase_metrics_v2.json'
    if gp.exists():
        g1_phase = (json.loads(gp.read_text()).get('result') or {}).get('protocols') or {}
    for p in ec['protocols']:
        if p['name'] not in names or p.get('kind') != 'periodic':
            continue
        for L in proto.sizes_of(p, ev):
            key = f"{p['name']}_L{L}"; cyc = (sc['protocols'].get(key) or {}).get('cycles')
            if not cyc:
                continue
            gcyc = (gsc['protocols'].get(key) or {}).get('cycles') or {}
            tf = ext / 'truth' / f'truth_{key}.npz'; truth_read[str(tf)] = sha(tf); t = dict(np.load(tf))
            M = {}
            for u, rr in refs.items():
                if f'pred/{u}_{key}.npz' in Po.rec['predictions']:
                    M[u] = Po.npz(f'pred/{u}_{key}.npz')['m']
                if f'pred/{rr["emu"]}_{key}.npz' in Pe.rec['predictions']:
                    M[rr['emu']] = Pe.npz(f'pred/{rr["emu"]}_{key}.npz')['m']
                if f'pred/{rr["mp7"]}_{key}.npz' in Pg.rec['predictions']:
                    M[rr['mp7']] = Pg.npz(f'pred/{rr["mp7"]}_{key}.npz')['m']
            e = contrasts(p, key, t, M, units, refs, cyc, gcyc, nb, rs)
            gm = ((g1_phase.get(key) or {}).get('methods') or {})
            dev = {n: abs(e['E_m2_phase'][n]['point'] - gm[n]['E_m2_phase']) for n in {r['mp7'] for r in refs.values()} if n in gm and n in M}
            bad = {n: d for n, d in dev.items() if not d <= 1e-12}
            if bad:
                raise RuntimeError(f'{key}: radius-7 E_m2_phase differs from G1 phase_metrics_v2.json: {bad}')
            e['mp7_phase_check'] = dict(checked=sorted(dev), max_abs_dev=max(dev.values()) if dev else None,
                                        note=None if dev else 'G1 phase_metrics_v2.json absent or without these units')
            res['protocols'][key] = dict(L=L, **e)
    tmp = Path(scratch or Path(str(base)).parent) / f'.rf_post_phase_{os.getpid()}.json'   # outside the locked base
    try:
        res['phase'] = phase_metrics.compute(_redirected(base, tmp), cfg, ext, list(units), nb, allow_ext)
    finally:
        if tmp.exists():
            tmp.unlink()
    h1 = input_hashes(base, ext, ref_base)
    if h1 != h0 or any(sha(f) != h for f, h in truth_read.items()):
        raise Refused('refused: inputs changed during the computation')
    res['score_frozen_point_gate'] = fg
    res['provenance'] = dict(inputs=h0, truth_files=truth_read, seed=SEED, nboot=nb, utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                             python=platform.python_version(), numpy=np.__version__, contract=k)
    return res


def bases(cfg_path, out):
    import phase_metrics
    return phase_metrics.bases('j2', cfg_path, out)


def _publish(dest, rec):
    """Atomic, never overwriting: write a temporary file next to dest, then os.link (fails if dest exists)."""
    tmp = dest.with_name(f'.{dest.name}.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    try:
        os.link(tmp, dest)
    finally:
        tmp.unlink()


def _same_run(dest, inputs, code, nb):
    """An existing result is 'already complete' iff it was computed from the same inputs, code gate, nboot and schema."""
    try:
        old = json.loads(dest.read_text())
    except (OSError, ValueError):
        return False
    pv = old.get('provenance') or {}
    return old.get('schema') == SCHEMA and pv.get('inputs') == inputs and old.get('code_gate') == code and pv.get('nboot') == nb


def all_failed(cfg_path, out):
    """True iff every unit of the task carries a VERIFIED TRAINING_FAILED marker (G1 j2_mlb.training_failed)."""
    rflib.register()
    import j2_mlb
    import mlb
    cfg = json.loads((out / 'cfg_effective.json').read_text()); k = cfg['i9_contract_seed']
    return all(j2_mlb.training_failed(mlb, cfg, out, k, m) for m in mlb.methods(cfg))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task'); ap.add_argument('--cfg'); ap.add_argument('--out'); ap.add_argument('--nboot', type=int)
    ap.add_argument('--unfrozen', action='store_true', help='tests only: skip the FREEZE_MANIFEST gate (recorded)')
    a = ap.parse_args(argv)
    cfgp, outp = tasks().get(a.task, (None, None))
    if not (a.cfg or cfgp):
        raise SystemExit('use --task or --cfg/--out')
    smoke = a.unfrozen or a.nboot is not None
    if smoke and not (a.cfg and a.out):
        raise Refused('refused: --unfrozen / --nboot are for tests only and need explicit --cfg and --out')
    name = 'rf_post.smoke.json' if smoke else RESULT
    cfg_path = Path(a.cfg).resolve() if a.cfg else HERE / cfgp; out = Path(a.out).resolve() if a.out else HERE / outp
    code = None
    if not a.unfrozen:
        import rf_freeze as freeze
        bad = freeze.check()
        if bad:   # public release: code / config hashes are reported, not enforced
            print('warning: FREEZE_MANIFEST.json does not verify (not enforced): ' + '; '.join(bad[:5]), file=sys.stderr, flush=True)
        code = dict(freeze_manifest_sha256=sha(freeze.MANIFEST)) if freeze.MANIFEST.exists() else 'not verified (FREEZE_MANIFEST.json missing)'
    code = code or 'SKIPPED (--unfrozen, tests only)'
    bjplib.use_mlb()
    bs = bases(cfg_path, out)
    if not bs:
        if (out / 'cfg_effective.json').exists() and all_failed(cfg_path, out):
            dest = out / 'i9' / name; dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                print('already complete (all units training failed):', dest); return 0
            _publish(dest, dict(schema=SCHEMA, status='all units training failed', code_gate=code, task=json.loads((out / 'cfg_effective.json').read_text()).get('rf'),
                                utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())))
            print('wrote', dest, '(all units training failed)'); return 0
        raise Refused('refused: no locked output found')
    for base, cfg, ext, us in bs:
        dest = base / name; units = {u: int(u.rsplit('_s', 1)[1]) for u in us}
        nb = a.nboot or int(cfg.get('nboot_i9', 1000))
        if dest.exists():
            h = input_hashes(base, ext, rpath(cfg['rf']['ref_mpnn7']['base']))
            if _same_run(dest, h, code, nb):
                print('already complete:', dest, flush=True); continue
            raise Refused(f'refused: {dest} exists and was computed from other inputs / code / nboot (never overwritten)')
        r = compute(base, cfg, ext, units, nb, bool(cfg.get('smoke_allow_external_integrity_failure')))
        r.update(schema=SCHEMA, definition=__doc__.split('Definitions')[1].strip(), code_gate=code,
                 cfg_sha256=sha(base.parent / 'cfg_effective.json') if (base.parent / 'cfg_effective.json').exists() else None,
                 task=(cfg.get('rf') or {}), argv=sys.argv)
        _publish(dest, r)
        print('wrote', dest, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
