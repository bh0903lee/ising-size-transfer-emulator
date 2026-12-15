"""I9 post-hoc stronger classical baseline (TDGL / model A on the coarse field).  EXPLORATORY; the frozen I9 decision
(studies/protocol/MAIN_OUT/prereg_decision.*) is not changed by anything here.  See PLAN.md.

Usage:  python b2.py <stage> --cfg cfg.json --out OUTDIR
        stages: targets | fit | predict | lock | verify | score   (one output directory = one config, h2h.effective_cfg)

  targets  contract-only fit targets (fit.contract_targets); skipped if the identity sidecar matches -> OUT/fit/targets.pt
  fit      static fit, kinetic fit, integrator check / h halving rule, hard gates (fit.kinetic_gates); skipped if the
           identity matches; gate failure -> OUT/fit/fit_FAILED.json and a hard stop in main mode -> OUT/fit/fit.json
  predict  TDGL rollouts of every cfg protocol at every cfg size through the FROZEN I9 run_protocol (proto.py, imported
           read-only), method tag 'tdgl'; resumable per file with a full identity (fit, config, code, RNG label, shape);
           stale files are moved to pred/invalidated/ and regenerated       -> OUT/pred/tdgl_<protocol>_L<L>.npz
  lock     hashes of cfg, code, fit outputs, predictions and access logs           -> OUT/LOCK.json (+ LOCK_LEDGER.txt)
  verify   own lock + ledger + fit gates + prediction identity (read-only)
  score    the ONLY stage that opens the reference run's truth: verifies our lock, the reference I9 lock and truth
           manifest (required for the main run), then scores tdgl next to the frozen reference predictions with the
           frozen I9 estimators (proto.errors, proto.cycles_report)        -> OUT/score.json, OUT/score.md
  After a lock (LOCK.json or LOCK_LEDGER.txt present) targets / fit / predict / lock are refused: only verify -> score.
  run_mode (cfg, default 'main'): in main every gate failure is a hard stop; 'smoke' keeps failures as labelled
  diagnostics (no tdgl-vs-emu comparison is produced from them).

TRUTH-ACCESS GUARD. Stages targets / fit / predict / lock install a Python audit hook (sys.addaudithook) that raises on
any attempt to open a file under the reference run directory (cfg 'ref_dir'), any path with a '/truth/' component, any
score.json / score.md / prereg_decision.* file, and anything under studies/verification/; every file opened is logged to
OUT/access_<stage>.log (predict: access_predict_<worker>.log, one per process), and the logs are hashed into the lock.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(NEXT / 'protocol')); sys.path.insert(0, str(NEXT / 'headtohead'))
sys.path.insert(0, str(NEXT / 'inhomog'))

# ------------------------------------------------------------------------------------------------ guard (before heavy imports)
_GUARD = dict(on=False, forbid=[], log=None, seen=set())


def _audit(event, args):
    if event != 'open' or not _GUARD['on'] or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.fsdecode(args[0])
    try:
        rp = os.path.realpath(p)
    except Exception:
        rp = p
    for f in _GUARD['forbid']:
        if f(rp):
            raise PermissionError(f'b2 truth-access guard: {rp} may not be opened in this stage')
    if _GUARD['log'] is not None and rp not in _GUARD['seen']:
        _GUARD['seen'].add(rp); _GUARD['log'].write(rp + '\n'); _GUARD['log'].flush()


sys.addaudithook(_audit)


def guard_on(cfg, out, stage, tag=None):
    """tag: worker tag of a parallel predict process -> its own access log (no shared appends, Audit N2-02)."""
    ref = os.path.realpath(resolve(cfg['ref_dir'])); ver = os.path.realpath(NEXT / 'verification')
    _GUARD['forbid'] = [lambda p: p == ref or p.startswith(ref + os.sep),
                        lambda p: f'{os.sep}truth{os.sep}' in p,
                        lambda p: os.path.basename(p) in ('score.json', 'score.md', 'prereg_decision.json', 'prereg_decision.md'),
                        lambda p: p.startswith(ver + os.sep)]
    _GUARD['log'] = open(out / f"access_{stage}{'_' + tag if tag else ''}.log", 'a'); _GUARD['seen'] = set(); _GUARD['on'] = True


import numpy as np  # noqa: E402
import torch  # noqa: E402

import fit  # noqa: E402
import tdgl  # noqa: E402
import proto  # noqa: E402  (frozen I9 code, imported read-only: schedule, run_protocol, errors, cycles_report)
import h2h  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id as h2h_contract_id  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402

METHOD = 'tdgl'
CODE = [HERE / 'b2.py', HERE / 'tdgl.py', HERE / 'fit.py', NEXT / 'protocol' / 'proto.py',
        NEXT / 'headtohead' / 'h2hlib' / 'sim.py', NEXT / 'headtohead' / 'h2hlib' / 'rollout.py',
        NEXT / 'headtohead' / 'h2hlib' / 'contract.py', NEXT / 'headtohead' / 'h2hlib' / 'stats.py',
        NEXT / 'headtohead' / 'h2hlib' / 'score.py']


H2H = NEXT / 'headtohead' / 'h2hlib'
STAGE_CODE = dict(   # code each stage's outputs depend on (cache identity; Audit N2-02). b2.py is in every set (conservative)
    targets=[HERE / 'b2.py', HERE / 'fit.py', H2H / 'contract.py', H2H / 'sim.py', H2H / 'stats.py'],
    fit=[HERE / 'b2.py', HERE / 'fit.py', HERE / 'tdgl.py', H2H / 'contract.py', H2H / 'sim.py', H2H / 'stats.py'],
    predict=[HERE / 'b2.py', HERE / 'tdgl.py', NEXT / 'protocol' / 'proto.py', H2H / 'sim.py', H2H / 'rollout.py'])
PRODUCTION_STAGES = ('targets', 'fit', 'predict', 'lock')
_LOG = dict(name='log.txt')


def resolve(p):
    p = Path(p); return p if p.is_absolute() else HERE / p


def log(out, *a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(out / _LOG['name'], 'a') as f:
        f.write(f"{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S} {s}\n")


def run_mode(cfg):
    """'main' (default, fail closed) or 'smoke' (gate failures allowed only as labelled diagnostics)."""
    return cfg.get('run_mode', 'main')


def _jh(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _atomic_text(path, text):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp'); tmp.write_text(text); os.replace(tmp, path)


def code_id(stage):
    return {os.path.relpath(p, NEXT): lock.sha256(p) for p in STAGE_CODE[stage]}


def env_id():
    return dict(device=DEV, torch=torch.__version__, numpy=np.__version__)


def refuse_if_locked(out, stage):
    """After a lock only verify -> score may run (Audit N2-02): no truth-free production stage may rewrite inputs."""
    if (out / 'LOCK.json').exists() or (out / 'LOCK_LEDGER.txt').exists():
        raise RuntimeError(f'{out} is locked (LOCK.json / LOCK_LEDGER.txt present): stage {stage!r} refused; '
                           f'after a lock only "verify" and "score" may run')


def _invalidate(paths, reason, sub):
    """Move stale outputs to <dir>/invalidated/ with a reason record (preserved, never silently overwritten)."""
    paths = [p for p in paths if p.exists()]
    if not paths:
        return
    stamp = f'{datetime.datetime.utcnow():%Y%m%dT%H%M%S}_{os.getpid()}'; d = paths[0].parent / 'invalidated'; d.mkdir(exist_ok=True)
    moved = []
    for p in paths:
        q = d / f'{p.name}.{stamp}'; os.replace(p, q); moved.append(str(q.name))
    with open(d / 'INVALIDATED.txt', 'a') as f:
        f.write(json.dumps(dict(utc=stamp, what=sub, moved=moved, reason=reason)) + '\n')


def targets_identity(cfg):
    F = cfg['fit']
    return dict(contract_id=h2h_contract_id(resolve(cfg['contract'])), Tc_source=cfg['Tc_source'],
                fit_cfg={k: F[k] for k in ('jk_groups', 'quench_blocks', 'quench_points', 'quench_chains')}, code=code_id('targets'))


def fit_identity(cfg, out):
    return dict(targets_sha256=lock.sha256(out / 'fit' / 'targets.pt'), Tc_source=cfg['Tc_source'], fit_cfg_sha256=_jh(cfg['fit']),
                T_range_check=cfg['T_range_check'], code=code_id('fit'))


def pred_identity(cfg, out, p, L):
    nrec = len(proto.schedule(p)[1])
    return dict(fit_sha256=lock.sha256(out / 'fit' / 'fit.json'), protocol=p, L=int(L), chains=cfg['eval']['chains'],
                burn=proto.burn_of(p, cfg['eval']), Tc_source=cfg['Tc_source'], code=code_id('predict'),
                rng_label=['protocol', METHOD, p['name'], int(L)], shape=[nrec, cfg['eval']['chains']])


def fit_ok(fr):
    return bool(fr.get('gates', {}).get('passed') is True and fr.get('integrator_unresolved') is False)


def mem_cap(cfg):
    """Per-process GPU memory cap (shared GPUs): cfg 'gpu_mem_gb'."""
    if DEV == 'cuda' and cfg.get('gpu_mem_gb'):
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1., cfg['gpu_mem_gb'] / tot))


# ------------------------------------------------------------------------------------------------ stages

def stage_targets(cfg, out):
    """Skipped when fit/targets.pt exists with a matching identity sidecar (contract id, target settings, code)."""
    refuse_if_locked(out, 'targets')
    (out / 'fit').mkdir(exist_ok=True); tp = out / 'fit' / 'targets.pt'; ip = out / 'fit' / 'targets.ident.json'
    ident = targets_identity(cfg)
    if tp.exists() and ip.exists():
        rec = json.loads(ip.read_text())
        if rec.get('identity') == ident and rec.get('env') == env_id() and rec.get('sha256') == lock.sha256(tp):
            log(out, 'targets: exists with the same identity (skip)'); return
    _invalidate([tp, ip], 'targets identity changed or sidecar missing', 'targets')
    C = Contract(resolve(cfg['contract'])); t0 = time.time()
    targ = fit.contract_targets(C, cfg['fit'])
    if abs(targ['quench']['Tq'] - cfg['Tc_source']) > 1e-5:
        log(out, f"note: contract quench Tq {targ['quench']['Tq']} differs from Tc_source {cfg['Tc_source']}")
    tmp = tp.with_name(f'.targets.{os.getpid()}.tmp'); torch.save(targ, tmp); os.replace(tmp, tp)
    _atomic_text(ip, json.dumps(dict(identity=ident, env=env_id(), sha256=lock.sha256(tp)), indent=1))
    log(out, f"targets: {len(targ['static']['T'])} static cells, {len(targ['tau']['T'])} closed tau cells "
             f"({len(targ['tau_data_dropped'])} unclosed data cells dropped), "
             f"{len(targ['quench']['k'])} quench points per size, {time.time() - t0:.0f}s")


def stage_fit(cfg, out):
    """Static + kinetic fit with the prespecified box-edge and h-halving rules, then the hard gates (fit.kinetic_gates).
    Gates passed -> fit/fit.json. Gates failed -> fit/fit_FAILED.json (failure diagnostic, never a prediction input);
    main mode stops (RuntimeError); smoke mode additionally writes fit.json marked diagnostic_only (plumbing only).
    Skipped when fit.json exists with a matching identity (targets sha, fit block, Tc, T range, code)."""
    refuse_if_locked(out, 'fit')
    fp, ip, fail = out / 'fit' / 'fit.json', out / 'fit' / 'fit.ident.json', out / 'fit' / 'fit_FAILED.json'
    ident = fit_identity(cfg, out)
    if fp.exists() and ip.exists():
        rec = json.loads(ip.read_text())
        if rec.get('identity') == ident and rec.get('env') == env_id() and rec.get('sha256') == lock.sha256(fp):
            log(out, 'fit: exists with the same identity (skip)'); return
    if fail.exists() and run_mode(cfg) == 'main' and json.loads(fail.read_text()).get('identity') == ident:
        raise RuntimeError(f'{fail} records a gate failure for this exact identity; stop and report (no automatic change)')
    _invalidate([fp, ip, fail, out / 'fit' / 'static_history.json'], 'fit identity changed or new fit requested', 'fit')
    targ = torch.load(out / 'fit' / 'targets.pt', weights_only=False); Tc = cfg['Tc_source']; F = cfg['fit']; t0 = time.time()
    st, hist = fit.fit_static(targ, F, Tc, log=lambda s: log(out, s)); st['box'] = F['box']; static_attempts = [st]
    hists = [dict(attempt=0, box=F['box'], evals=hist)]
    if any(st['at_box_edge'].values()):   # prespecified rule: widen every hit side by one box width, refit once from scratch
        box = {k: list(v) for k, v in F['box'].items()}
        for k, hit in st['at_box_edge'].items():
            if hit:
                w = box[k][1] - box[k][0]; th_k = st['theta'][k]
                if th_k - box[k][0] < box[k][1] - th_k:
                    box[k][0] = max(box[k][0] - w, 1e-3) if k == 'b' else box[k][0] - w
                else:
                    box[k][1] += w
        log(out, f'static fit at box edge {st["at_box_edge"]}: refit once with box {box}')
        st, hist = fit.fit_static(targ, dict(F, box=box), Tc, log=lambda s: log(out, s)); st['box'] = box; static_attempts.append(st)
        hists.append(dict(attempt=1, box=box, evals=hist))   # both attempts kept (Audit N2-02)
    log(out, f"static fit: theta {st['theta']} crn_loss {st['crn_loss']:.4g} final_loss {st['final_loss']:.4g} "
             f"evals {st['n_evals']} edge {st['at_box_edge']} ({time.time() - t0:.0f}s)")
    _atomic_text(out / 'fit' / 'static_history.json', json.dumps(dict(attempts=hists), indent=0, default=float))
    Tr = [min(cfg['T_range_check']), max(cfg['T_range_check'])]
    h = tdgl.stable_hmax(st['theta'], Tc, np.linspace(*Tr, 25), F['kinetic']['h_cap']); kins = []
    for it in range(F['kinetic']['max_halvings'] + 1):
        t1 = time.time(); kin = fit.fit_kinetic(st['theta'], targ, F['kinetic'], Tc, h, log=lambda s: log(out, s)); kins.append(kin)
        log(out, f"kinetic fit (h={h:.4g}): chosen {kin['chosen']} gamma0 {kin['gamma0']:.4g} g1 {kin['g1']:.3g} "
                 f"loss {kin['final_loss']:.4g} integrator {kin['integrator_check']} ({time.time() - t1:.0f}s)")
        if kin['integrator_check']['passed']:
            break
        h /= 2
    kin = kins[-1]
    th = dict(st['theta'], gamma0=kin['gamma0'], g1=kin['g1'])
    gates = fit.kinetic_gates(kin, st['theta'], Tc, cfg['T_range_check'], F['kinetic'].get('tau_min_closed_frac', .5))
    halvings = [dict(h=k['h'], mala_acceptance=k['integrator_check']['mala_acceptance'],
                     dyn_mean_abs_dlm2_half_h=k['integrator_check']['dyn_mean_abs_dlm2_half_h'],
                     capped_h=k['integrator_check']['capped_h'], capped_h_half=k['integrator_check']['capped_h_half'],
                     quench_capped=k['quench_capped'], passed=k['integrator_check']['passed'],
                     fail_reasons=k['integrator_check']['fail_reasons']) for k in kins]
    res = dict(theta=th, h_max=kin['h'], static=st, static_attempts=static_attempts, kinetic=kin, kinetic_attempts=kins,
               halvings=halvings, integrator_unresolved=not kin['integrator_check']['passed'], gates=gates,
               identity=ident, fit_s=time.time() - t0, device=DEV)
    if not gates['passed']:
        _atomic_text(fail, json.dumps(dict(res, status='FAILED_GATES (diagnostic only; never a prediction input)'), indent=1, default=float))
        log(out, 'fit GATES FAILED', json.dumps(gates['reasons']))
        if run_mode(cfg) != 'smoke':
            raise RuntimeError(f'fit gates failed (main mode, hard stop): {gates["reasons"]}')
        res['diagnostic_only'] = True   # smoke: plumbing continues, every downstream output is labelled diagnostic
    _atomic_text(fp, json.dumps(res, indent=1, default=float))
    _atomic_text(ip, json.dumps(dict(identity=ident, env=env_id(), sha256=lock.sha256(fp)), indent=1))
    log(out, 'fit ok' if gates['passed'] else 'fit written as DIAGNOSTIC ONLY (smoke)', json.dumps(th))


def _atomic_savez(path, **kw):
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, path)


def stage_predict(cfg, out, only=None):
    """Resumable per file. A prediction is skipped only if its sidecar <name>.json records the sha256 of the existing
    file AND the same identity (fit sha, protocol definition, size, chains, burn, Tc, stage code, RNG label, shape) and
    environment; otherwise the stale pair is moved to pred/invalidated/ and regenerated (only the affected descendants).
    Refused when the fit gates failed (main mode) or the directory is locked. --only lets processes share the work."""
    refuse_if_locked(out, 'predict')
    mem_cap(cfg); fr = json.loads((out / 'fit' / 'fit.json').read_text()); th = fr['theta']
    diag = not fit_ok(fr)
    if diag and run_mode(cfg) != 'smoke':
        raise RuntimeError(f"fit gates not passed (integrator_unresolved={fr.get('integrator_unresolved')}, "
                           f"gates={fr.get('gates', 'missing')}): no prediction in main mode")
    pred = out / 'pred'; pred.mkdir(exist_ok=True); ev = cfg['eval']
    cost = predict_cost(cfg, th, fr['h_max']); _atomic_text(out / 'predict_cost.json', json.dumps(cost, indent=1))
    if cost['substeps_L128eq'] > cfg['predict_max_substeps_L128eq']:   # prespecified stop rule (shared GPUs): no automatic change
        raise RuntimeError(f"predicted cost {cost} exceeds predict_max_substeps_L128eq; stop and report")
    for p in cfg['protocols']:
        if only and p['name'] not in only:
            continue
        for L in proto.sizes_of(p, ev):
            name = f"{METHOD}_{p['name']}_L{L}"; f = pred / f'{name}.npz'; side = pred / f'{name}.json'
            ident = pred_identity(cfg, out, p, L)
            if f.exists() and side.exists():
                sd = json.loads(side.read_text())
                if sd.get('identity') == ident and sd.get('env') == env_id() and lock.sha256(f) == sd.get('sha256'):
                    log(out, f'predict: {name} exists with the same identity (resume)'); continue
                _invalidate([f, side], 'prediction identity/env/sha mismatch (parent changed)', name)
            elif f.exists() or side.exists():
                _invalidate([f, side], 'incomplete prediction pair', name)
            k = tdgl.TDGLKernel(th, cfg['Tc_source'], fr['h_max']); t0 = time.time(); tdgl.ACC.update(n=0, acc=0.)
            r = proto.run_protocol('emu', k, L, p, ev['chains'], proto.burn_of(p, ev), METHOD)
            if not (np.isfinite(r['m']).all() and np.isfinite(r['ec']).all()):
                raise FloatingPointError(f'non-finite prediction {name}')
            want = tuple(ident['shape'])
            if tuple(np.shape(r['m'])) != want or tuple(np.shape(r['ec'])) != want:
                raise ValueError(f'{name}: prediction shape {np.shape(r["m"])} != expected {want}')
            _atomic_savez(f, **r)
            _atomic_text(side, json.dumps(dict(identity=ident, env=env_id(), sha256=lock.sha256(f), seconds=time.time() - t0,
                                               substeps=k.n_substeps, chains=ev['chains'], diagnostic_only=diag,
                                               mala_acceptance=float(tdgl.ACC['acc']) / max(tdgl.ACC['n'], 1),
                                               device=DEV, fit_sha256=ident['fit_sha256']), indent=1))
            log(out, f"predict: {name} {time.time() - t0:.0f}s substeps {k.n_substeps}")


def predict_cost(cfg, th, h_max):
    """Total integrator substeps of the predict stage in units of an L=128, 1320-chain lattice (upper bound: every block
    uses the substep count of the largest mobility on the protocol's temperature range). Non-finite or non-positive
    mobility/step is a hard stop (Audit N2-01)."""
    if not (math.isfinite(h_max) and h_max > 0):
        raise FloatingPointError(f'non-finite or non-positive h_max {h_max}')
    tot, per = 0., {}
    for p in cfg['protocols']:
        Tk = proto.schedule(p)[0]; gams = [th['gamma0'] * math.exp(th['g1'] * (cfg['Tc_source'] / T - 1)) for T in Tk]
        if not all(math.isfinite(g) and g > 0 for g in gams):
            raise FloatingPointError(f"non-finite or non-positive gamma(T) on protocol {p['name']}")
        gmax = max(gams); n = max(1, math.ceil(gmax / h_max - 1e-6))
        for L in proto.sizes_of(p, cfg['eval']):
            c = (proto.burn_of(p, cfg['eval']) + len(Tk)) * n * (L / 128) ** 2 * cfg['eval']['chains'] / 1320
            per[f"{p['name']}_L{L}"] = dict(blocks=proto.burn_of(p, cfg['eval']) + len(Tk), substeps_per_block=n, L128eq=c); tot += c
    return dict(substeps_L128eq=tot, per=per, note='13.5 ms per L128eq substep measured on a shared A6000 (diag/gpu_timing_probe.log)')


def expected_preds(cfg):
    return [f"pred/{METHOD}_{p['name']}_L{L}.{x}" for p in cfg['protocols'] for L in proto.sizes_of(p, cfg['eval']) for x in ('npz', 'json')]


def access_logs(out):
    return sorted(p.name for p in out.glob('access_*.log') if p.name != 'access_lock.log')


def check_predictions(cfg, out):
    """Every expected prediction: present, npz sha == sidecar sha, sidecar identity == identity recomputed from the
    CURRENT fit/config/code (transitive validity). Returns a list of problems."""
    probs = []
    for p in cfg['protocols']:
        for L in proto.sizes_of(p, cfg['eval']):
            name = f"{METHOD}_{p['name']}_L{L}"; f = out / 'pred' / f'{name}.npz'; side = out / 'pred' / f'{name}.json'
            if not (f.exists() and side.exists()):
                probs.append(f'{name}: missing'); continue
            sd = json.loads(side.read_text())
            if sd.get('sha256') != lock.sha256(f):
                probs.append(f'{name}: npz sha differs from sidecar')
            if sd.get('identity') != pred_identity(cfg, out, p, L):
                probs.append(f'{name}: identity differs from the current fit/config/code')
    return probs


def stage_lock(cfg, out):
    lp = out / 'LOCK.json'
    if lp.exists() or (out / 'LOCK_LEDGER.txt').exists():
        raise FileExistsError(f'{lp} (or its ledger) exists; one lock per output directory')
    miss = [r for r in expected_preds(cfg) if not (out / r).exists()]
    if miss:
        raise FileNotFoundError(f'missing predictions: {miss}')
    fr = json.loads((out / 'fit' / 'fit.json').read_text()); diag = not fit_ok(fr)
    if diag and run_mode(cfg) != 'smoke':
        raise RuntimeError('fit gates not passed: no lock in main mode')
    fsha = lock.sha256(out / 'fit' / 'fit.json')   # transitive validity: every prediction must come from the current fit
    stale = [r for r in expected_preds(cfg) if r.endswith('.json') and json.loads((out / r).read_text()).get('fit_sha256') != fsha]
    if stale:
        raise RuntimeError(f'predictions made from a different fit.json: {stale}')
    probs = check_predictions(cfg, out)
    if probs:
        raise RuntimeError(f'prediction provenance check failed: {probs}')
    files = ['cfg_effective.json', 'fit/fit.json', 'fit/fit.ident.json', 'fit/targets.pt', 'fit/targets.ident.json',
             'fit/static_history.json'] + expected_preds(cfg)
    files += access_logs(out)   # every truth-free stage / worker log; access_lock.log is still being written
    rec = dict(created_utc=f'{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S}', created_epoch=time.time(), method=METHOD,
               run_mode=run_mode(cfg), diagnostic_only=diag,
               files={r: lock.sha256(out / r) for r in files}, code={str(p): lock.sha256(p) for p in CODE},
               note='post-hoc exploratory baseline; predictions fixed before the score stage opens any reference truth')
    lp.write_text(json.dumps(rec, indent=1))
    with open(out / 'LOCK_LEDGER.txt', 'a') as f:
        f.write(f"{rec['created_utc']} {lock.sha256(lp)}\n")
    log(out, 'lock ok', lock.sha256(lp)[:16], '(DIAGNOSTIC ONLY: fit gates failed)' if diag else '')


def verify_own_lock(out):
    lp = out / 'LOCK.json'; rec = json.loads(lp.read_text()); d = lock.sha256(lp)
    changed = [r for r, h in rec['files'].items() if not (out / r).exists() or lock.sha256(out / r) != h]
    code = [p for p, h in rec['code'].items() if not os.path.exists(p) or lock.sha256(p) != h]
    led = [l.split()[-1] for l in (out / 'LOCK_LEDGER.txt').read_text().split('\n') if l.strip()]
    if code:   # code hashes are not pinned in the released code: reported (code_changed) and warned, not fatal
        warnings.warn(f'locked code files changed: {code}')
    return dict(ok=not changed and led == [d], lock_sha256=d, changed=changed, code_changed=code, ledger=led,
                created_utc=rec['created_utc'], diagnostic_only=rec.get('diagnostic_only', True))


def stage_verify(cfg, out):
    """Post-lock check (the only other stage allowed after a lock): own lock + ledger, fit gates, prediction identity
    against the current fit/config/code. Raises on any problem (non-zero exit)."""
    own = verify_own_lock(out); fr = json.loads((out / 'fit' / 'fit.json').read_text())
    probs = check_predictions(cfg, out); ok_fit = fit_ok(fr)
    rep = dict(own_lock=own, fit_gates_passed=ok_fit, prediction_problems=probs, run_mode=run_mode(cfg))
    print(json.dumps(rep, indent=1), flush=True)
    if not own['ok'] or probs or (not ok_fit and run_mode(cfg) != 'smoke'):
        raise RuntimeError(f'verify failed: {rep}')
    return rep


def interpret_primary(entry, cfg):
    """Prespecified post-hoc reading (PLAN.md section 6, Audit N2-03). d = |rel_emu| - |rel_tdgl| on the common truth
    bootstrap (negative = emu closer to the truth); margin = cfg score.equivalence_margin (absolute units of rel A_m).
    T1  ci95_lo(d) > -margin   ONE-SIDED: tdgl inferiority limited to within the margin (better included). This is NOT
        an equivalence statement (the interval need not lie in [-margin, +margin]; e.g. ci95 = [0.4, 0.6] is T1 = tdgl
        better). Never report T1 as 'practically the same' / 'equivalent'. The cfg key name equivalence_margin is historical.
    T2  ci95_hi(d) < -margin and |rel_tdgl| < 0.5 |rel_fss_t|   emu better by more than the margin; gap to fss_t reduced
    T3  ci95_hi(d) < -margin and |rel_tdgl| >= 0.5 |rel_fss_t|  failure of the same order as the extrapolation baseline
    INCONCLUSIVE  the interval contains -margin;  NOT_ASSESSABLE  no stationary-window paired statistic for emu/tdgl.
    CI overlap is never used. The frozen I9 decision is unchanged by any outcome."""
    m = cfg['score'].get('equivalence_margin'); c = entry.get('cycles', {}); pr = c.get('primary')
    if m is None:
        return dict(token='NOT_ASSESSABLE', reason='no prespecified equivalence_margin in cfg')
    if not pr or not pr.get('ci95') or not all(x is not None and math.isfinite(x) for x in pr['ci95']):
        return dict(token='NOT_ASSESSABLE', reason='no stationary-window paired statistic (tdgl or emu not stationary)', margin=m)
    lo, hi = pr['ci95']; met = c.get('methods', {})
    rt, rf = met.get(METHOD, {}).get('A_m_rel'), met.get('fss_t', {}).get('A_m_rel')
    if lo > -m:
        tok = 'T1'
    elif hi < -m:
        tok = 'T3' if (rt is not None and rf is not None and rt >= .5 * rf) else 'T2'
    else:
        tok = 'INCONCLUSIVE'
    return dict(token=tok, statistic=pr.get('statistic'), point=pr.get('point'), ci95=[lo, hi], margin=m,
                abs_rel_tdgl=rt, abs_rel_fss_t=rf, seed_distribution={k: v for k, v in c.get('primary_distribution', {}).items()},
                meaning=_T_MEANING[tok], note='post-hoc exploratory; frozen I9 decision unchanged')


_T_MEANING = dict(
    T1='one-sided: TDGL inferiority to emu limited to within the margin under this exploratory rule (TDGL better included); not equivalence',
    T2='emu better than TDGL by more than the margin; TDGL closes part of the gap to fss_t',
    T3='emu better than TDGL by more than the margin; TDGL failure of the same order as fss_t',
    INCONCLUSIVE='the paired interval contains -margin; no ordering is claimed')


def fit_support(fr, targ=None):
    """Per-loss-term support counts and the full dropped-cell lists of the fit (Audit re-audit 2026-10-19 section 8).
    Reporting only: no decision reads this. fr = fit.json; targ = fit/targets.pt (optional, for the static/quench counts)."""
    kin = fr.get('kinetic', {}); ts = kin.get('tau_support', {}); st = fr.get('static', {})
    out = dict(note='reporting only; decisions unchanged. tau_min_closed_frac and the margin were set after I9 was public.',
               min_tau_closed_frac=fr.get('gates', {}).get('min_tau_closed_frac'))
    if targ is not None:
        S = targ['static']; mv = np.asarray(st.get('model_val', S['val']), float); r = np.asarray(S['val'], float)
        out['static'] = dict(n_cells=int(len(S['L'])), n_observables=int(r.shape[1]) if r.ndim == 2 else None,
                             n_residuals=int(r.size), n_finite_model=int(np.isfinite(mv).sum()),
                             by_L={int(L): int((S['L'] == L).sum()) for L in sorted(set(S['L'].tolist()))})
        q = targ['quench']; out['quench'] = dict(n_points_per_size=int(len(q['k'])), sizes=[int(L) for L in targ['sizes']])
    out.setdefault('quench', {})['covered_by_size'] = {str(L): bool(c.get('covered')) for L, c in kin.get('quench_cover_chosen', {}).items()}
    out['quench']['note'] = 'uncovered points enter the loss with the prespecified penalty residual 10; a size not covered fails the gate'
    out['tau'] = dict(n_data_closed_cells_used_as_targets=ts.get('n_data_cells'), n_model_closed=ts.get('n_model_closed'),
                      by_L=ts.get('by_L'), heldout_size_cells_used=ts.get('heldout_size_cells_used'),
                      n_data_unclosed_dropped=len(ts.get('data_unclosed_dropped', [])),
                      n_model_unclosed_dropped=len(ts.get('model_unclosed_dropped', [])),
                      data_unclosed_dropped=ts.get('data_unclosed_dropped', []),
                      model_unclosed_dropped=ts.get('model_unclosed_dropped', []))
    return out


def stage_score(cfg, out):
    own = verify_own_lock(out)
    if not own['ok']:
        raise RuntimeError(f'own lock failed: {own}')
    probs = check_predictions(cfg, out)
    if probs:
        raise RuntimeError(f'prediction provenance check failed: {probs}')
    fr = json.loads((out / 'fit' / 'fit.json').read_text()); comparable = fit_ok(fr) and not own['diagnostic_only']
    if not comparable and run_mode(cfg) != 'smoke':
        raise RuntimeError('fit gates not passed or lock is diagnostic-only: no score in main mode')
    ref = resolve(cfg['ref_dir']); rcfg = json.loads((ref / 'cfg_effective.json').read_text())
    rv = lock.verify(ref / 'LOCK.json', ref); rtm = lock.verify_truth_manifest(ref, rv['lock_sha256'])
    integrity = dict(ref_lock_ok=rv['ok'], ref_truth_manifest_ok=rtm['ok'], ref_lock_sha256=rv['lock_sha256'],
                     ref_lock_problems={k: rv[k] for k in ('changed_predictions', 'config_changed', 'code_changed') if rv.get(k)})
    if cfg['require_ref_integrity'] and not (rv['ok'] and rtm['ok']):
        raise RuntimeError(f'reference integrity failed: {integrity}')
    rprot = {p['name']: p for p in rcfg['protocols']}
    for p in cfg['protocols']:   # the estimand is the reference run's protocol set, verbatim
        if rprot.get(p['name']) != p:
            raise ValueError(f"protocol {p['name']} differs from the reference run's definition")
        for L in proto.sizes_of(p, cfg['eval']):
            if L not in proto.sizes_of(p, rcfg['eval']):
                raise ValueError(f"size {L} not scored in the reference run for {p['name']}")
    P = lock.Locked(ref / 'LOCK.json', ref); Tc = P.json('pred/classical_info.json')['gpfss']['Tc']
    nb = cfg['score']['nboot']; rs = np.random.RandomState(cfg['score']['seed']); pcfg = rcfg.get('periodic')
    kern = [n for n in cfg['score']['ref_kernels'] if n in rcfg['kernels']]; pts = [n for n in ('relax', 'fss_t')]
    primary = dict(cfg['score']['primary']); repl = [u for u in rcfg.get('replication_methods', []) if u in kern]
    res = dict(own_lock=own, integrity=integrity, Tc_split=Tc, primary=primary, protocols={}, note=cfg['note'],
               binding=dict(own_lock_sha256=own['lock_sha256'], ref_lock_sha256=rv['lock_sha256'],
                            ref_truth_manifest_sha256=rtm.get('manifest_sha256'), scorer_sha256=lock.sha256(HERE / 'b2.py'),
                            frozen_proto_sha256=lock.sha256(NEXT / 'protocol' / 'proto.py')),
               comparison_status='COMPARABLE' if comparable else
               'DIAGNOSTIC_ONLY: fit gates failed; no tdgl-vs-emu comparison is made from this run',
               fit_gates=fr.get('gates'),
               fit_support=fit_support(fr, torch.load(out / 'fit' / 'targets.pt', weights_only=False)
                                       if (out / 'fit' / 'targets.pt').exists() else None))
    if not comparable:
        primary = {}; res['primary'] = {'note': 'no post-hoc pair: fit gates failed (diagnostic-only run)'}
    for p in cfg['protocols']:
        for L in proto.sizes_of(p, cfg['eval']):
            key = f"{p['name']}_L{L}"; t = dict(np.load(ref / 'truth' / f'truth_{key}.npz')); T = t['T']; ts = t['t']
            if str(t['lock_sha']) != rv['lock_sha256'] and cfg['require_ref_integrity']:
                raise RuntimeError(f'truth {key} not bound to the reference lock')
            K = {n: P.npz(f'pred/{n}_{key}.npz') for n in kern}
            K[METHOD] = dict(np.load(out / 'pred' / f'{METHOD}_{key}.npz'))
            if not (np.array_equal(K[METHOD]['t'], ts) and np.allclose(K[METHOD]['T'], T)):
                raise ValueError(f'{key}: schedule mismatch with the truth')
            Q = {n: P.npz(f'pred/{n}_{key}.npz') for n in pts}; B = t['m'].shape[1]

            def errs(ti, ki):
                m2t, ect = (t['m'][:, ti] ** 2).mean(1), t['ec'][:, ti].mean(1)
                r = {n: proto.errors(p, T, (k['m'][:, ki[n]] ** 2).mean(1), k['ec'][:, ki[n]].mean(1), m2t, ect, Tc) for n, k in K.items()}
                r.update({n: proto.errors(p, T, q['m2'], q['ec'], m2t, ect, Tc) for n, q in Q.items()})
                return r
            point = errs(np.arange(B), {n: np.arange(k['m'].shape[1]) for n, k in K.items()})
            boots = [errs(strat_resample(rs, B), {n: strat_resample(rs, k['m'].shape[1]) for n, k in K.items()}) for _ in range(nb)]
            summ = {}
            for m, r in point.items():
                summ[m] = {}
                for k_, x in r.items():
                    bs = np.array([b[m][k_] for b in boots], float); fin = np.isfinite(bs)
                    summ[m][k_] = dict(point=proto._f(x), se=proto._f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None)
            # paired difference tdgl - emu on every E metric (same truth resample)
            pair = {}
            for k_ in (point[METHOD] if comparable else []):
                d0 = point[METHOD][k_] - point['emu'][k_] if 'emu' in point else None
                if d0 is not None and np.isfinite(d0):
                    db = np.array([b[METHOD][k_] - b['emu'][k_] for b in boots], float); db = db[np.isfinite(db)]
                    sd = float(db.std(ddof=1)) if len(db) > 1 else None
                    pair[k_] = dict(point=float(d0), ci95=[d0 - 1.96 * sd, d0 + 1.96 * sd] if sd else None)
            fl = []
            for _ in range(100):
                a, b = strat_halves(rs, B)
                fl.append(proto.errors(p, T, (t['m'][:, a] ** 2).mean(1), t['ec'][:, a].mean(1), (t['m'][:, b] ** 2).mean(1), t['ec'][:, b].mean(1), Tc))
            fm = np.nanmean([f['E_m2'] for f in fl])
            entry = dict(protocol=p, L=L, summary=summ, paired_tdgl_minus_emu=pair,
                         noise_floor_E_m2=dict(half_split=float(fm), rollout=float(fm / math.sqrt(2)), point=float(fm / 2)),
                         curves=dict(t=ts.tolist(), T_applied=T.tolist(), truth_m2=(t['m'] ** 2).mean(1).tolist(),
                                     tdgl_m2=(K[METHOD]['m'] ** 2).mean(1).tolist()))
            if p['kind'] == 'periodic':
                pr = primary if primary.get('protocol') == p['name'] and primary.get('L') == L else None
                entry['cycles'] = proto.cycles_report(p, t, dict(np.load(ref / 'truth' / f'pilot_{key}.npz')), K, Q, rs, nb, pcfg, pr,
                                                      replication=repl if pr else None)
                if pr:
                    res['posthoc_interpretation'] = interpret_primary(entry, cfg)
                W = entry['cycles']['pilot_window']
                if W:
                    cyc = proto.cycle_of(ts, p); sel = np.isin(cyc, W)
                    entry['window_mean_m2'] = {n: float(((k['m'] ** 2).mean(1))[sel].mean()) for n, k in K.items()}
                    entry['window_mean_m2']['truth'] = float(((t['m'] ** 2).mean(1))[sel].mean())
            res['protocols'][key] = entry
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=proto._f))
    (out / 'score.md').write_text(report(res)); print(report(res), flush=True)


def report(res):
    ks = ['E_m2', 'E_m2_dis', 'E_m2_ord', 'E_ec', 'E_m2_final']
    L_ = [f"# I9 post-hoc baseline 2 (TDGL / model A) - EXPLORATORY; the frozen I9 decision is unchanged",
          f"own lock {res['own_lock']['ok']} {res['own_lock']['created_utc']} sha {res['own_lock']['lock_sha256'][:16]}; "
          f"reference lock ok {res['integrity']['ref_lock_ok']}, truth manifest ok {res['integrity']['ref_truth_manifest_ok']}",
          f"E_m2 split at Tc_GP = {res['Tc_split']:.4f} (from the reference classical_info, as in I9); post-hoc comparison: {json.dumps(res['primary'])}",
          f"comparison status: {res.get('comparison_status')}",
          f"post-hoc interpretation (PLAN section 6): {json.dumps(res.get('posthoc_interpretation'), default=proto._f)}",
          'T1 is a one-sided bound (TDGL inferiority within the margin, better included), never an equivalence claim.',
          f"fit support per loss term (reporting only): {json.dumps(res.get('fit_support'), default=proto._f)}", '']
    for key, r in res['protocols'].items():
        fl = r['noise_floor_E_m2']
        L_ += [f"## {key}", f"noise floor E_m2: half_split {fl['half_split']:.4f}, rollout {fl['rollout']:.4f}, point {fl['point']:.4f}", '',
               '| method | ' + ' | '.join(ks) + ' |', '|' + '---|' * (len(ks) + 1)]
        for m, s in r['summary'].items():
            L_.append(f'| {m} | ' + ' | '.join('—' if s[k]['point'] is None else f"{s[k]['point']:.4f} ± {s[k]['se']:.2g}"
                                               if s[k]['se'] is not None else f"{s[k]['point']:.4f}" for k in ks) + ' |')
        L_.append('paired tdgl - emu: ' + ', '.join(f"{k} {v['point']:+.4f} {['%.4f' % x for x in v['ci95']] if v['ci95'] else ''}"
                                                   for k, v in r['paired_tdgl_minus_emu'].items()))
        if 'cycles' in r:
            c = r['cycles']
            L_.append(f"window: {c['pilot_window']}; {c['comparison']}; window-mean m2 {json.dumps({k: round(v, 4) for k, v in r.get('window_mean_m2', {}).items()})}")
            if 'primary' in c:
                L_.append(f"POST-HOC pair: {json.dumps(c['primary'], default=proto._f)}")
            if 'primary_distribution' in c:
                L_.append(f"over units: {json.dumps({k: v for k, v in c['primary_distribution'].items() if k != 'units'}, default=proto._f)}")
            for m, x in c['methods'].items():
                if 'dA_m' in x:
                    L_.append(f"- {m}: stationary; rel_A_m {x['rel_A_m']:.3f} {[round(v, 3) for v in x['rel_A_m_ci95']]}; rel_A_e {x['rel_A_e']:.3f}")
                else:
                    L_.append(f"- {m}: {x.get('status', 'no window')}; transient |dA_m| {[round(v, 4) for v in x['transient_abs_dA_m']]}")
        L_.append('')
    return '\n'.join(L_)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['targets', 'fit', 'predict', 'lock', 'verify', 'score'])
    ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', help='predict: subset of protocol names (parallel processes)')
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage in PRODUCTION_STAGES:
        refuse_if_locked(out, a.stage)   # before anything is written (cfg_effective, logs)
    cfg, _ = h2h.effective_cfg(a.cfg, out)
    tag = None
    if a.stage == 'predict':
        tag = '+'.join(sorted(a.only)) if a.only else 'all'
        _LOG['name'] = f'log_predict_{tag}.txt'   # per-worker log (no shared appends)
    if a.stage in PRODUCTION_STAGES:
        guard_on(cfg, out, a.stage, tag if a.stage == 'predict' else None)
    t0 = time.time()
    if a.stage == 'predict':
        stage_predict(cfg, out, a.only)
    else:
        dict(targets=stage_targets, fit=stage_fit, lock=stage_lock, verify=stage_verify, score=stage_score)[a.stage](cfg, out)
    _GUARD['on'] = False
    # one timing file per stage / worker, written atomically (no shared read-modify-write between GPU workers)
    td = out / 'timing'; td.mkdir(exist_ok=True); name = a.stage + (f'_{tag}' if tag else '')
    _atomic_text(td / f'{name}.json', json.dumps(dict(stage=a.stage, worker=tag, seconds=time.time() - t0, pid=os.getpid(),
                                                      end_utc=f'{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S}'), indent=1))


if __name__ == '__main__':
    main()
