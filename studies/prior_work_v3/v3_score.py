"""prior_work_v3 stage C scoring (PLAN.md s6): the D-v3 driven predictions (OUT/dxi, locked by the frozen dxi lock) scored
against run A's truth with run A's estimators, run A's small systems / baselines and run A's C4r5 predictions.

Usage:  python -B v3_score.py [--out OUT/dxi] [--ref ../prior_work/OUT_dxi_A] [--replay]
        -> <out>/score_v3.json, <out>/score_families_v3.json, <out>/score_families_v3.md, then <out>/SCORE_DONE.json
        --replay: score run A alone (no D-v3 role, our lock not needed) and check the reproduction only (tests).
Method wording (Audit r1 V8): "D_s2 with DPM-Solver-v3 at 32 evaluations, using site-pooled EMS estimated from the
small-system training pool".

Order and integrity (refused otherwise):
  0. no score file exists yet (outputs are never overwritten). The stage B gate is NOT a prerequisite (stages are
     independent; pre-freeze audit B1): its state at scoring time is recorded mandatorily in score_families_v3.json
     (gate_v3) and in the md (gate_state: done -> sha256, V_eq, passed; otherwise the status, the claim and the
     failure-log names, and the md says 'Stage B: not available'), so it can never be silently missing (Audit r1 V5).
  1. OUR lock first: <out>/LOCK.json passes lock.preflight (predictions, cfg, code, ledgers unchanged; the truth items of
     lock.verify do not apply: this study has no truth of its own). Nothing of run A's truth is opened before this.
  2. run A by sha256 (cfg_v3 drive.reference_sha256): LOCK.json, truth/TRUTH_MANIFEST.json, score.json,
     score_families.json, cfg_effective.json, pred/DROPPED.json; truth files == TRUTH_MANIFEST (lock.verify_truth_manifest
     with run A's lock digest); run A predictions unchanged and complete (lock.verify changed / unlocked predictions empty)
     and every truth npz carries run A's lock digest; truth files newer than the lock (mtime, preserved by the return)
     and the truth manifest completed after the lock (its own record). lock.verify's code / config / artifact / ledger
     items name absolute paths of the host that ran run A (cfg_v3 drive.reference_root = /home/user/mirror): they are
     RE-VERIFIED after relocating that root to this repository root (verify_reference_lock, Audit r1 V3): every code and
     config hash, every artifact directory and every ledger entry (= [run A lock digest] under the original lock path).
     The only exemption is itemised: a ledger listed in cfg_v3 drive.reference_unreturned_ledgers that was never
     returned to this host (recorded); any real mismatch, or a path outside the two roots, is refused.
     Every locked prediction is hash-checked again when read (lock.Locked).
  3. scoring cfg S = run A cfg_effective + the D-v3 role (kernel entry, emu seed, role_map) + pw_pairs D-v3 vs C4r5.
     Per period: frozen dxi.score_P(S, P, run A DROPPED, truth from run A, Locked dispatch: pred/<role>_* from our lock,
     everything else from run A's lock). The bootstrap of every unit is keyed by its own (role, P, L) (dxi.Run), so run
     A's units are reproduced: every run A entry of score.json must be reproduced within the stated tolerance (else refused).
  4. families and paired contrasts: frozen pw_post.convert (lk_post) with the v3 kernel presented as 'pw_diff' (a
     prior-work method, not a reference model), frozen lk_pair.compute (per seed) and pw_post.pooled (pooled over
     C4r5 seeds 1-3), with run A's pw_pairs kept: every run A entry of every period block of score_families.json
     (models, model_pairs, baselines, truth, small, steady_state / finite_window lists, ...) and n18.role_map must be
     reproduced within the stated tolerance (else refused).
     "Reproduced within the stated numerical tolerance" (Audit r1 V9; not 'exactly'): the period sets are equal; structure,
     keys, strings, integers and booleans identical (bool and int are different types, int and float too); floats with
     |a - b| <= RTOL max(1, |b|), RTOL = 1e-9, i.e. an ABSOLUTE tolerance of 1e-9 for |b| < 1 (the baselines'
     least-squares fits sum in a host-dependent order: last-bit differences on another host); NaN = NaN. The largest
     relative and absolute deviations are recorded. New entries of the D-v3 role / family are removed before the
     comparison only where run A has no such key (run A's files are checked to contain neither name, so the removal can
     never hide a run A entry).
  5. publication (Audit r1 V2): score_v3.json is serialised ONCE; those bytes are written and their sha256 is the
     n18.score_json_sha256 of score_families_v3.json; SCORE_DONE.json (last) records the sha256 of the three files and
     of our LOCK.json; v3.score_status checks all of them against the files on disk.
     lk_pair / pw_post open <out>/LOCK.json and <out>/truth themselves; here they get a read-only lock view (`View`)
     that returns the verifications of steps 1-2 and the Locked dispatch, and run A's directory for the truth.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_dxi  # noqa: E402
import v3 as V3  # noqa: E402
dxi = v3_dxi.dxi
from h2hlib import lock  # noqa: E402

RTOL = 1e-9     # floating-point summation order (BLAS / NNLS of the baselines) differs between hosts; same tolerance as lk_pair's cross-check


def deq(a, b, path='', diffs=None, dev=None):
    """Structural equality with NaN == NaN; floats with |a - b| <= RTOL max(1, |b|); identical structure, keys, strings,
    ints and booleans, with exact types (True != 1, 1 != 1.0). Returns the list of differing paths; dev (dict) collects
    the largest relative and absolute float deviations."""
    diffs = [] if diffs is None else diffs; dev = {} if dev is None else dev
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f'{path}/{k}: missing on one side')
            else:
                deq(a[k], b[k], f'{path}/{k}', diffs, dev)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f'{path}: length {len(a)} != {len(b)}')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                deq(x, y, f'{path}[{i}]', diffs, dev)
    elif type(a) is not type(b):
        diffs.append(f'{path}: type {type(a).__name__} != {type(b).__name__} ({str(a)[:40]} / {str(b)[:40]})')
    elif isinstance(a, float) and math.isnan(a) and math.isnan(b):
        pass
    elif isinstance(a, float):
        ab = abs(a - b); r = ab / max(1., abs(b))
        if r > dev.get('max_rel', -1.):
            dev.update(max_rel=r, at=path)
        dev['max_abs'] = max(dev.get('max_abs', 0.), ab) if ab == ab else float('nan')
        dev['n_inexact'] = dev.get('n_inexact', 0) + (a != b); dev['n_float'] = dev.get('n_float', 0) + 1
        if not r <= RTOL:
            diffs.append(f'{path}: {a!r} != {b!r}')
    elif a != b:
        diffs.append(f'{path}: {str(a)[:60]} != {str(b)[:60]}')
    return diffs


def norm(x):
    return json.loads(json.dumps(x, default=dxi._f))


class Dispatch:
    """lock.Locked for the union: pred/<role>_* from our lock, everything else from run A's lock (both hash-checked)."""

    def __init__(s, LA, LV, role):
        s.LA, s.LV, s.pre = LA, LV, f'pred/{role}_'

    def _of(s, rel):
        return s.LV if (s.LV is not None and str(rel).startswith(s.pre)) else s.LA

    def path(s, rel):
        return s._of(rel).path(rel)

    def npz(s, rel):
        return s._of(rel).npz(rel)

    def json(s, rel):
        return s.LA.json(rel)


class View:
    """Read-only stand-in for h2hlib.lock inside lk_pair / pw_post (module docstring, step 4)."""

    def __init__(s, vA, tmA, D):
        s.vA, s.tmA, s.D = vA, tmA, D; s.sha256 = lock.sha256

    def verify(s, *a, **k):
        return dict(s.vA, ok=True)

    def verify_truth_manifest(s, *a, **k):
        return dict(s.tmA, ok=True)

    def Locked(s, *a, **k):
        return s.D


def verify_reference_lock(A, src_root, dst_root, unreturned=()):
    """lock.verify of run A with its host root relocated (module docstring, step 2; Audit r1 V3). A = run A directory under
    dst_root; src_root = the root the lock recorded (absolute paths); unreturned = dst-relative ledger paths allowed to be
    absent here. Returns (lock.verify record, relocation record); raises SystemExit on any real mismatch."""
    A, dst_root, src_root = Path(A).resolve(), Path(dst_root).resolve(), Path(src_root)
    try:
        relA = A.relative_to(dst_root)
    except ValueError:
        raise SystemExit(f'run A directory {A} is not under this repository root {dst_root}')
    lp = A / 'LOCK.json'; rec = json.loads(lp.read_text()); d = lock.sha256(lp); v = lock.verify(lp, A)
    bad = [f'{k}: {v[k]}' for k in ('changed_predictions', 'unlocked_predictions', 'truth_not_after_lock', 'truth_without_lock_sha') if v[k]]
    if not v['truth_files']:
        bad.append('no truth files')

    def loc(p):
        p = Path(p)
        for root in (src_root, dst_root):
            try:
                return dst_root / p.relative_to(root), root != dst_root
            except ValueError:
                pass
        return None, False
    n = dict(code=0, config=0, artifacts=0, ledgers=0, relocated=0); allowed = []
    for kind in ('code', 'config'):
        for p, h in rec[kind].items():
            q, r = loc(p); n['relocated'] += r
            if q is None:
                bad.append(f'{kind} {p}: outside {src_root} and {dst_root}')
            elif not q.is_file() or lock.sha256(q) != h:
                bad.append(f'{kind} {p}: missing or different at {q}')
            else:
                n[kind] += 1
    for a, files in rec.get('artifacts', {}).items():
        q, r = loc(a); n['relocated'] += r
        if q is None or not q.is_dir() or lock._dir_hashes(q) != files:
            bad.append(f'artifact {a}: missing, outside the roots or changed')
        else:
            n['artifacts'] += 1
    orig = str(src_root / relA / 'LOCK.json')
    for lg in rec.get('ledgers', []):
        q, r = loc(lg); n['relocated'] += r
        if q is None:
            bad.append(f'ledger {lg}: outside {src_root} and {dst_root}'); continue
        if not q.is_file():
            if os.path.relpath(q, dst_root) in unreturned:
                allowed.append(dict(ledger=lg, local=str(q), why='not returned to this host; listed in cfg_v3 drive.reference_unreturned_ledgers'))
            else:
                bad.append(f'ledger {lg}: missing at {q}')
            continue
        e = [ln.split()[-2] for ln in q.read_text().splitlines() if len(ln.split()) >= 5 and ln.split()[-1] == orig]
        if e != [d]:
            bad.append(f'ledger {lg}: entries for {orig} are {e}, want [{d}]')
        else:
            n['ledgers'] += 1
    if not n['ledgers']:
        bad.append('no ledger confirms the run A lock digest')
    tmr = json.loads((A / 'truth' / 'TRUTH_MANIFEST.json').read_text())
    if not str(tmr.get('completed_utc', '')) >= str(rec['created_utc']):
        bad.append(f"truth manifest completed {tmr.get('completed_utc')} not after the lock {rec['created_utc']}")
    if bad:
        raise SystemExit('run A lock not verified (relocated ' + f'{src_root} -> {dst_root}):\n  ' + '\n  '.join(bad[:30]))
    return v, dict(src_root=str(src_root), dst_root=str(dst_root), original_lock_path=orig, checked=n, allowed_exemptions=allowed,
                   truth_manifest_completed_utc=tmr.get('completed_utc'), lock_created_utc=rec['created_utc'])


def check_reference(c3, A):
    """Step 2. Returns (lock verify record, truth manifest record, relocation record)."""
    bad = {k: V3.sha256(A / k) for k, h in c3['drive']['reference_sha256'].items() if V3.sha256(A / k) != h}
    if bad:
        raise SystemExit(f'run A reference files differ from cfg_v3: {sorted(bad)}')
    dr = c3['drive']
    v, reloc = verify_reference_lock(A, dr['reference_root'], HERE.parents[1], tuple(dr.get('reference_unreturned_ledgers', ())))
    tm = lock.verify_truth_manifest(A, v['lock_sha256'])
    if not tm['ok']:
        raise SystemExit(f'run A truth manifest check failed: {tm}')
    return v, tm, reloc


def score_cfg(cfgA, cfgV, c3):
    S = copy.deepcopy(cfgA); dr = c3['drive']; role = dr['role']
    if cfgV is not None:
        S['kernels'][role] = copy.deepcopy(cfgV['kernels'][role]); S['emu']['seeds'] = sorted(S['emu']['seeds'] + cfgV['emu']['seeds'])
        S['role_map'][role] = dr['family']; S['pw_pairs'] = S['pw_pairs'] + [list(p) for p in dr['pairs']]
    return S


def strip_new(new, old, fam, role):
    """new restricted to what old has (dict keys of old; list items not naming the new family / role) for the identity check."""
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: strip_new(new[k], old[k], fam, role) if k in old else new[k] for k in new if k in old or not (fam in k or role in k)}
    if isinstance(new, list) and isinstance(old, list):
        keep = [x for x in new if not (isinstance(x, (str, list)) and (fam in json.dumps(x) or role in json.dumps(x)))]
        return [strip_new(x, y, fam, role) for x, y in zip(keep, old)] if len(keep) == len(old) else keep
    return new


def gate_state(c3, o3):
    """Stage B state at scoring time (pre-freeze audit B1): always a record, never a prerequisite."""
    f = V3.gate_file(c3, o3); st = V3.gate_status(c3, o3); r = dict(file=f.name, status=st)
    if f.exists():
        r['sha256'] = V3.sha256(f)
    if st == 'done':
        g = json.loads(f.read_text()); r.update({k: g.get(k) for k in ('passed', 'V_eq', 'sampler', 'net_sha256', 'ems_sha256')})
    cl = sorted(o3.glob('claim/gate/by')) + sorted(o3.glob('returned/*/claim/gate/by'))      # on the NAS: diagnostics of the return
    r['claim'] = cl[-1].read_text().strip() if cl else None
    r['fail_logs'] = sorted(str(x.relative_to(o3)) for x in list(o3.glob('fail/gate.*')) + list(o3.glob('returned/*/fail/gate.*')))
    return r


def gate_md(g):
    if g['status'] == 'done':
        return f"Stage B gate (same net and sampler {g['sampler']}): V_eq {g['V_eq']}, passed {g['passed']} ({g['file']}, sha256 {g['sha256'][:12]}...)."
    return (f"Stage B: not available (status {g['status']}" + (f"; claim {g['claim']}" if g['claim'] else '')
            + (f"; failure log {', '.join(g['fail_logs'])}" if g['fail_logs'] else '') + '); stage C is scored regardless (stages are independent).')


def publish(o, raw, fr, md, lock_v3_sha):
    """Step 5: the score_v3.json bytes are `raw` (serialised once), hashed into fr; SCORE_DONE.json last."""
    if V3.score_status(None, None, o) != 'todo':
        raise SystemExit(f'{o}: score files exist already (refused; outputs are never overwritten)')
    h = hashlib.sha256(raw).hexdigest()
    if fr['n18']['score_json_sha256'] != h:
        raise SystemExit('families record does not carry the sha256 of the score_v3.json bytes')
    V3.put(o / 'score_v3.json', raw); V3.put(o / 'score_families_v3.json', json.dumps(fr, indent=1)); V3.put(o / 'score_families_v3.md', md)
    files = {f: V3.sha256(o / f) for f in V3.SCORE_FILES}
    if files['score_v3.json'] != h:
        raise SystemExit('score_v3.json on disk differs from the serialised bytes')
    V3.put(o / 'SCORE_DONE.json', json.dumps(dict(files=files, lock_v3_sha256=lock_v3_sha, utc=time.strftime('%F %T', time.gmtime())), indent=1))
    if V3.score_status(None, None, o) != 'done':
        raise SystemExit('published score set does not verify')


def run(out, A, replay=False, log=print, periods=None, v3out=None):
    """v3out: the v3 OUT holding gate/ (tests only; production: out.parent, which must be the run cfg's v3.out)."""
    c3, _ = V3.load_cfg(HERE / 'cfg_v3.json'); dr = c3['drive']; role, fam = dr['role'], dr['family']; t0 = time.time()
    LV = cfgV = vV = None; o3 = None
    if not replay:                                           # step 0: no earlier score (the gate is recorded, not required)
        o3 = Path(v3out) if v3out is not None else out.parent
        if V3.score_status(None, None, out) != 'todo':
            raise SystemExit(f'{out}: score files exist already ({V3.score_status(None, None, out)}): refused')
    if not replay:                                           # step 1: our lock, before anything of run A's truth
        vV = lock.preflight(out / 'LOCK.json', out); LV = lock.Locked(out / 'LOCK.json', out)
        cfgV = json.loads((out / 'cfg_effective.json').read_text()); v3_dxi.check_cfg(cfgV, c3, v3_dxi.reference_cfg(c3))
        if v3out is None and v3_dxi.resolve(cfgV['v3']['out']).resolve() != out.parent.resolve():
            raise SystemExit(f'{out} is not the dxi directory of the run cfg v3.out')
        need = [j['file'] for j in dxi.jobs(cfgV, LV.json('pred/DROPPED.json'))]
        if sorted(need + ['pred/DROPPED.json']) != LV.names('pred/'):
            raise SystemExit(f'our lock does not hold exactly the planned predictions: {LV.names("pred/")}')
    vA, tmA, reloc = check_reference(c3, A)                # step 2
    LA = lock.Locked(A / 'LOCK.json', A); cfgA = json.loads((A / 'cfg_effective.json').read_text())
    rawA = (A / 'score.json').read_text() + (A / 'score_families.json').read_text()
    if role in rawA or fam in rawA:
        raise SystemExit(f'run A score files mention {role} / {fam}: the removal of new entries could hide run A content')
    scA = json.loads((A / 'score.json').read_text()); famA = json.loads((A / 'score_families.json').read_text())
    drop = LA.json('pred/DROPPED.json')
    if LV is not None and LV.json('pred/DROPPED.json')['P'] != drop['P']:
        raise SystemExit('dropped periods differ from run A')
    S = score_cfg(cfgA, cfgV, c3); D = Dispatch(LA, LV, role)
    if periods is not None:                                  # tests only: a subset of the periods for scoring and pairs
        S['periods'] = [r for r in S['periods'] if r['P'] in periods]
    if LV is not None:
        v3_dxi.install()
    res = dict(plan='studies/prior_work_v3/PLAN.md s6 (frozen dxi estimators; run A truth, small systems, baselines and C4r5 reused)',
               lock_v3=vV, lock=vA, truth_manifest=tmA, reference_lock_relocation=reloc, host=socket.gethostname(), dropped=drop,
               chronology=('our predictions were locked (LOCK.json, created ' + (vV['created_utc'] if vV else '-') + ') before this scorer opened run A\'s truth; '
                           'run A\'s truth was generated before our predictions existed (it carries run A\'s lock digest), independently of this model'),
               binding=dict(lock_v3_sha256=vV['lock_sha256'] if vV else None, lock_sha256=vA['lock_sha256'], truth_manifest_sha256=tmA['manifest_sha256'],
                            scorer_sha256=lock.sha256(dxi.HERE / 'dxi.py'), v3_score_sha256=lock.sha256(HERE / 'v3_score.py'), plan_sha256=lock.sha256(HERE / 'PLAN.md')),
               net_sha256=dict(json.loads(LA.rec['note'])['net_sha256'], **({role: cfgV['kernels'][role]['sha256']} if cfgV else {})), nboot=S['nboot'], P={})
    diffs = []; dev = {}
    for r in S['periods']:
        P = r['P']
        if P in drop['P'] or (periods is not None and P not in periods):     # periods: tests only
            continue
        t1 = time.time(); o = norm(dxi.score_P(S, P, drop, lambda f: dict(np.load(A / f)), D.npz)); res['P'][str(P)] = o
        d = deq(strip_new(o, scA['P'][str(P)], fam, role), scA['P'][str(P)], f'P{P}', dev=dev); diffs += d
        log(f'scored P={P} in {time.time() - t1:.0f} s; run A reproduced: {not d}')
    res['reproducibility_I9'] = scA.get('reproducibility_I9')
    if periods is None and sorted(res['P']) != sorted(scA['P']):
        diffs.append(f"score.json periods {sorted(res['P'])} != run A {sorted(scA['P'])}")
    if diffs:
        raise SystemExit('run A not reproduced within the stated tolerance:\n  ' + '\n  '.join(diffs[:20]))
    res['run_A_reproduced'] = dict(score_json=True, rtol=RTOL, rule='|a - b| <= rtol max(1, |b|) (absolute 1e-9 below 1); exact types; NaN = NaN',
                                   deviation=dict(dev), note='every run A entry of the score.json period blocks reproduced within the stated numerical tolerance; D-v3 entries excluded')
    res['wall_s_score_P'] = time.time() - t0
    raw = json.dumps(res, indent=1, default=dxi._f).encode()     # THE bytes of score_v3.json (serialised once; V2)
    # step 4: families and pairs
    import lk_pair
    import pw_dxi
    import pw_post
    Sv = copy.deepcopy(S)
    for mc in Sv['kernels'].values():
        if mc.get('type') == v3_dxi.V3_TYPE:
            mc['type'] = 'pw_diff'
    fr = pw_post.convert(json.loads(raw), Sv); fr['n18']['score_json_sha256'] = hashlib.sha256(raw).hexdigest()
    per, pool = pw_post.expand(S); real = dxi.lock
    try:
        dxi.lock = View(vA, tmA, D)
        for P, v in lk_pair.compute(A, dict(S, n16_pairs=per), json.loads(raw)).items():
            fr['P'][P]['model_pairs'] = v
        for P, v in pw_post.pooled(A, S, json.loads(raw), pool).items():
            fr['P'][P]['model_pairs'].update(v)
    finally:
        dxi.lock = real; pw_dxi.install()
        if LV is not None:
            v3_dxi.install()
    fr = norm(fr); fr['intervals_note'] = pw_post.CONDITIONAL
    dev2 = {}
    if periods is None and sorted(fr['P']) != sorted(famA['P']):
        diffs.append(f"families periods {sorted(fr['P'])} != run A {sorted(famA['P'])}")
    for P, blk in famA['P'].items():
        if P not in fr['P']:
            if periods is None or int(P) in periods:
                diffs.append(f'families P{P}: missing')
            continue
        diffs += deq(strip_new(fr['P'][P], blk, fam, role), blk, f'families P{P}', dev=dev2)       # the whole period block
    rmA = (famA.get('n18') or {}).get('role_map', {})
    diffs += deq(strip_new(fr['n18'].get('role_map', {}), rmA, fam, role), rmA, 'families n18/role_map', dev=dev2)
    if diffs:
        raise SystemExit('run A families / pairs not reproduced within the stated tolerance:\n  ' + '\n  '.join(diffs[:20]))
    fr['run_A_reproduced'] = dict(period_blocks=True, model_pairs=True, models=True, rtol=RTOL, rule=res['run_A_reproduced']['rule'], deviation=dev2,
                                  score_json_deviation=dict(dev))
    if o3 is not None:
        fr['gate_v3'] = gate_state(c3, o3)                   # mandatory, whatever its state (B1)
    fr['wall_s'] = time.time() - t0
    if not replay:
        md = (pw_post.table(fr, 'C4r5') + f'\n\nD-v3 = {c3["net"]["name"]} with DPM-Solver-v3 at 32 evaluations, using site-pooled EMS estimated from the '
              'small-system training pool (studies/prior_work_v3). Run A units reproduced within the stated numerical tolerance '
              f'(|a - b| <= {RTOL:g} max(1, |b|)); truth, small systems, baselines and C4r5 from run A. ' + gate_md(fr['gate_v3']) + '\n')
        publish(out, raw, fr, md, vV['lock_sha256'])
    log(f'done in {time.time() - t0:.0f} s')
    return res, fr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(HERE / 'OUT' / 'dxi')); ap.add_argument('--ref', default=None); ap.add_argument('--replay', action='store_true')
    a = ap.parse_args(argv); c3, _ = V3.load_cfg(HERE / 'cfg_v3.json')
    run(Path(a.out).resolve(), Path(a.ref).resolve() if a.ref else V3.rel(c3['drive']['reference_dir']).resolve(), a.replay)
    return 0


if __name__ == '__main__':
    sys.exit(main())
