"""Potts replication of the matched comparison (equilibrium extrapolation under one information contract).

Usage:  python potts_eq.py <stage> --cfg CFG --out OUT [--only NAME ...] [--candidate LR,ITERS] [--sizes L ...]
  stages: contract | classical | select | kernels | lock | truth | truth_pass1 | truth_decide | truth_extend |
          truth_finalize | score | all
The first call copies CFG to OUT/cfg_effective.json; later calls must pass an identical CFG (the lock hashes it).
Long jobs are normally driven by potts_run.py (claim states, retries, DAG); every stage is also callable directly.

Pipeline (mirror of matched_comparison/h2h.py; the Ising-specific pieces replaced, everything else imported unchanged):
  contract   pottslib.contract.generate (L <= 24 coarse block-count trajectories, wide + fine grid, quench frames)
  classical  GP-FSS = fsslib/fss.py via h2hlib.fssw and h2h.gpfss_input (unchanged) on the contract's
             per-chain |M|^2, |M|^4; evaluation grid = broad Ts + n_dense GP-supported points + n_cross common points
             (same rule and code path as h2h.stage_classical), fixed BEFORE any rollout or truth
  select     PottsEmu AR4-RF5 per model seed, pottslib.select (rollout_val; Ising-study grid; one edge expansion). Candidate
             cache keyed by a selection identity (contract/split/arch/seed/code/device). Per-candidate
             commit (staging dir -> commit record under work/sel_commit/ = commit point -> pt, json, sidecar moved ->
             record removed); recovery completes a verified commit record or invalidates; pt/json of unknown provenance
             are never sealed; each job touches only its own candidate; the final selection runs in a private staging
             directory and commits only the candidates it trained.
             Final: pred/net_<m>.pt + pred/net_<m>.manifest.json (net SHA, method/seed, architecture,
             contract/split, selection cfg, chosen, code hashes, selection-record hash)
  kernels    eq_curve rollouts of the VERIFIED selected checkpoints, one job per (method, L), resumable checkpoints in
             work/ckpt/, atomic output + sidecar recording the actual net hash / grid / chains / burn / nrec / RNG label
  lock       verifies every net manifest and rollout sidecar against the current config, then h2hlib.lock.create over
             pred/** + code + config + contract file set; ledger LOCK_LEDGER.txt. Production stages refuse to
             run once LOCK.json exists.
  truth      after the lock (preflight), RNG label 'truth|<lock sha[:16]>' (--lock-digest HEX: HEX instead of the
             LOCK.json digest, no preflight; reproduces a released truth stream from the frozen config and eval grid); explicit one-time stationarity extension
             state machine (truth_pass1 -> truth_decide -> truth_extend -> truth_finalize); the truth manifest is
             written only after the procedure is complete. verify_pass1_bundle (NPZ + sidecar +
             state as one parent: recorded state sha, declared identity, shapes, accumulators reproduce the NPZ) and
             verify_decision (decision recomputed read-only from pass 1 + the fixed rule) are the runner completion
             tests and are re-run by decide / extend / finalize
  score      h2hlib.score.score_eq unchanged + an explicit GP-FSS support block (pre-lock GP status, finite
             m2/U4 counts on the common region) + SCORE_BINDING.json (score / lock / truth manifest / scorer hashes)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('potts')
HERE = Path(__file__).resolve().parent
from pottslib import H2H, H2HLIB  # noqa: E402,F401
from pottslib import guard as G_  # noqa: E402
from pottslib.contract import Contract, contract_id, generate  # noqa: E402
from pottslib.emu import new_emu  # noqa: E402
from pottslib.guard import ProvenanceError  # noqa: E402
from pottslib.rollout import ACC_KEYS, acc_out, eq_curve, eq_extend  # noqa: E402
from pottslib.select import select_and_train  # noqa: E402
from pottslib.sim import DEV  # noqa: E402
from h2hlib import fssw, lock  # noqa: E402
from h2hlib.score import score_eq  # noqa: E402
from h2hlib.stationarity import eq_diagnostics  # noqa: E402
import h2h  # noqa: E402  (gpfss_input only)

LIB = HERE / 'pottslib'
CODE = [Path(__file__).resolve()] + sorted(LIB.glob('*.py')) + \
       [H2H / 'h2h.py'] + sorted(H2HLIB.glob('*.py')) + [isingemu.path('lib/fsslib/fss.py'),
                                                       isingemu.path('studies/driven_protocols/proto.py')]
MODEL_CODE = [LIB / 'emu.py', LIB / 'sim.py', LIB / 'select.py', LIB / 'rollout.py', H2HLIB / 'kernels.py', H2HLIB / 'sim.py']
ROLL_CODE = [LIB / 'rollout.py', LIB / 'emu.py', LIB / 'sim.py', LIB / 'guard.py', H2HLIB / 'sim.py', H2HLIB / 'kernels.py']
SCORER_CODE = [Path(__file__).resolve(), HERE / 'decide.py', H2HLIB / 'score.py', H2HLIB / 'stationarity.py',
               H2HLIB / 'stats.py', H2HLIB / 'lock.py']
MIN_SUPPORT = 5
TASK_LEDGER = lambda: Path(os.environ['POTTS_TASK_LEDGER']) if os.environ.get('POTTS_TASK_LEDGER') else None   # optional extra ledger
LOCK_DIGESTS = {}    # --lock-digest: resolved run directory -> truth digest override (hex); default sha256 of LOCK.json
CHECK_CODE = True    # --no-code-hash: lock verification skips the code-file hashes
BASE = Path(os.environ.get('POTTS_BASE') or isingemu.data_path('potts'))   # base of relative run paths in configs (eq_run, ...)
_r7 = lambda x: round(float(x), 7)


def effective_cfg(cfg_path, out):
    out.mkdir(parents=True, exist_ok=True); eff = out / 'cfg_effective.json'
    cfg = json.loads(Path(cfg_path).read_text())
    if eff.exists():
        if json.loads(eff.read_text()) != cfg:
            raise RuntimeError(f'{eff} differs from {cfg_path}: one output folder = one config')
    else:
        shutil.copyfile(cfg_path, eff)
    if cfg.get('placeholder'):
        raise RuntimeError(f"config is a placeholder: {cfg['placeholder']}")
    for n, mc in cfg.get('methods', {}).items():
        if mc.get('compile'):
            raise RuntimeError(f'{n}: torch.compile is not adopted for the Potts replication')
    return cfg, eff


def work(out):
    return Path(out) / 'work'


def refuse_after_lock(out, stage):
    """production stages never run after the lock (they would overwrite locked predictions)."""
    if (Path(out) / 'LOCK.json').exists():
        raise RuntimeError(f'{stage}: LOCK.json exists - production stages are refused after the lock')


def _timing(out, key, sec):
    """One file per (key, attempt) under work/timing/ (no shared read-modify-write file between jobs)."""
    G_.atomic_write_json(work(out) / 'timing' / f'{key}.{os.getpid()}.{time.time_ns()}.json', dict(key=key, wall_s=sec, utc=G_.utc()))


def timing_summary(out):
    t = {}
    for p in sorted((work(out) / 'timing').glob('*.json')):
        r = json.loads(p.read_text()); t[r['key']] = t.get(r['key'], 0.) + r['wall_s']
    return t


def stage_contract(cfg, out):
    refuse_after_lock(out, 'contract')
    t0 = time.time(); meta = generate(cfg['contract'], out / 'contract'); _timing(out, 'contract', time.time() - t0)
    print('contract ok; pilot centre', meta['pilot']['centre'], 'T_fine', meta['T_fine'], flush=True)


def stage_classical(cfg, out):
    """Same code path as h2h.stage_classical (without the quench dynamic-scaling part, which is not part of this replication)."""
    refuse_after_lock(out, 'classical')
    C = Contract(out / 'contract'); tg = cfg['targets']; pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); win = cfg.get('gpfss_relative_window', .08)
    tsm, gate = h2h.gpfss_input(C, pred / 'gpfss_input' / f"tsm_{cfg['target_name']}.npz", win)
    sc = tg.get('support_scan', dict(n=201, pad=.01))
    Ls_s, Ts_s, grid = fssw.scan_pairs(tg['sizes'], min(tg['Ts']) - sc['pad'], max(tg['Ts']) + sc['pad'], sc['n'])
    Ls_r = Ls_s + [L for L in tg['sizes'] for _ in tg['Ts']]; Ts_r = Ts_s + [float(T) for _ in tg['sizes'] for T in tg['Ts']]
    res = fssw.run_gpfss(tsm, Ls_r, Ts_r, pred / 'gpfss.json', method=cfg.get('gpfss_method', 'all'), max_size=max(tg['sizes']),
                         relative_window=win)
    tab = fssw.table(res)
    okT = {L: set(_r7(t) for t in fssw.ok_temperatures(tab, L)) & set(_r7(t) for t in grid) for L in tg['sizes']}
    nd, nc = tg.get('n_dense', 9), tg.get('n_cross', 9)
    dense = {L: fssw.pick_inside(sorted(okT[L]), nd) for L in tg['sizes']}
    cross = {f'{a}_{b}': fssw.pick_inside(sorted(okT[a] & okT[b]), nc) for a, b in tg.get('crossing_pairs', [])}
    egrid = {}
    for L in tg['sizes']:
        s = set(_r7(t) for t in tg['Ts']) | set(_r7(t) for t in dense[L])
        for key, T in cross.items():
            if str(L) in key.split('_'):
                s |= set(_r7(t) for t in T)
        egrid[str(L)] = sorted(s)
    ev = dict(grid=egrid, cross=cross, dense={str(L): v for L, v in dense.items()}, broad=list(map(float, tg['Ts'])),
              support={str(L): [min(okT[L]), max(okT[L])] if okT[L] else None for L in tg['sizes']},
              rule='broad Ts + n_dense among GP-FSS ok scan points per size + n_cross among the joint ok points of each pair')
    G_.atomic_write_json(pred / 'eval_grid.json', ev)
    pts = {}; st = fssw.status_table(res); codes = {'ok': 0, 'outside_support': 1, 'failed': 2}
    for L in tg['sizes']:
        Gd = egrid[str(L)]; pts[f'T_L{L}'] = np.asarray(Gd)
        pts[f'U4_L{L}'] = fssw.lookup(tab, L, Gd, 'U4'); pts[f'm2_L{L}'] = fssw.lookup(tab, L, Gd, 'm2')
        c = np.array([codes[st.get((int(L), _r7(T)), 'failed')] for T in Gd]); pts[f'status_L{L}'] = c; pts[f'promised_L{L}'] = c != 1
    G_.atomic_savez(pred / 'gpfss_points.npz', **pts)
    info = dict(gpfss_selected=res.get('selected_candidate'), gpfss_status=res.get('status'), relative_window=win, **gate,
                gpfss_parameters=res.get('model', {}).get('parameters'),
                eval_grid_sizes={L: len(v) for L, v in egrid.items()}, contract_id=contract_id(out / 'contract'),
                sees='per-chain |M|^2, |M|^4 + R-hat/ESS from contract frames (L<=24)')
    G_.atomic_write_json(pred / 'classical_info.json', info); _timing(out, 'gpfss', time.time() - t0)
    print('classical ok:', json.dumps({k: info[k] for k in ('gpfss_status', 'gpfss_parameters', 'eval_grid_sizes')}), flush=True)


# ------------------------------------------------------------------------------------------------ selection
def factory_of(mc, C):
    c0 = C.meta['pilot']['centre']
    return lambda: new_emu(mc.get('variant', 'AR4-RF5'), centre=c0, hidden=mc.get('hidden', 64)).to(DEV)


def sel_identity(cfg, out, name):
    """Everything that determines a selection candidate's trained weights (except its own lr / iters)."""
    mc = cfg['methods'][name]; C = Contract(out / 'contract', verify=False); s = mc['selection']
    return dict(schema='potts_sel_identity_v1', contract_id=contract_id(out / 'contract'), method=name, seed=mc['seed'],
                variant=mc.get('variant', 'AR4-RF5'), hidden=mc.get('hidden', 64), centre=float(C.meta['pilot']['centre']),
                train_sizes=list(mc['train_sizes']), train_on_quench=bool(mc.get('train_on_quench', False)),
                quench_fraction=float(mc.get('quench_fraction', .25)),
                split=dict(val_frac=s.get('val_frac', .25), split_seed=s.get('split_seed', 20261020)), eval_every=s.get('eval_every'),
                code=G_.code_sha(MODEL_CODE), torch=torch.__version__, device=DEV, compile=False, precision='float32')


def sel_cache(cfg, out, name):
    return out / 'pred' / f'sel_{name}' / G_.sha_obj(sel_identity(cfg, out, name))[:16]


# ------------------------------------------------------------------------------------------------ candidate commit
CAND_SCHEMA = 'potts_candidate_sidecar_v2'


def _cand_files(cache, cn):
    c = Path(cache); return c / f'{cn}.pt', c / f'{cn}.json', c / f'{cn}.sidecar.json'


def _intent_path(cache, cn):
    """Commit records live under work/ (never under the locked pred/ tree): <out>/work/sel_commit/sel_<m>/<id16>/<cn>.json"""
    c = Path(cache); return c.parents[1].parent / 'work' / 'sel_commit' / c.parent.name / c.name / f'{cn}.json'


def _clear_intent(cache, cn):
    ip = _intent_path(cache, cn)
    if ip.exists():
        ip.unlink()


def _roll_files(cache, cn):
    return sorted(p for p in Path(cache).glob(f'{cn}.roll_*.json'))


def _roll_bind(rf):
    return rf.with_name(rf.name + '.bind')


def cand_names(cache):
    c = Path(cache)
    if not c.exists():
        return []
    n = {p.name[:-3] for p in c.glob('cand_*.pt')} | {p.name[:-len('.sidecar.json')] for p in c.glob('cand_*.sidecar.json')}
    n |= {p.name[:-5] for p in c.glob('cand_*.json') if '.roll_' not in p.name and not p.name.endswith('.sidecar.json')}
    ic = _intent_path(c, 'x').parent
    n |= {p.name[:-5] for p in ic.glob('cand_*.json')} if ic.exists() else set()
    return sorted(n)


def candidate_status(cache, cn, isha):
    """READ-ONLY state of one cached candidate: ('complete', sidecar) | ('pending_commit', why) | ('absent', None) |
    ('unsealed', why) | ('invalid', why). 'complete' requires: no pending commit record, a sidecar (schema CAND_SCHEMA) of this selection
    identity and this candidate name, and pt/json files with exactly the sidecar's hashes."""
    pt, js, sc = _cand_files(cache, cn)
    if _intent_path(cache, cn).exists():
        return 'pending_commit', 'a commit record exists (commit not finished)'
    if not sc.exists():
        return ('unsealed', 'pt/json without a commit sidecar (unknown provenance)') if (pt.exists() or js.exists()) else ('absent', None)
    try:
        rec = json.loads(sc.read_text())
    except (OSError, ValueError) as e:
        return 'invalid', f'candidate sidecar unreadable: {e}'
    if rec.get('schema') != CAND_SCHEMA or rec.get('name') != cn:
        return 'invalid', 'candidate sidecar of another schema / candidate'
    if rec.get('identity_sha') != isha:
        return 'invalid', 'candidate sidecar of another selection identity'
    if not pt.exists() or not js.exists():
        return 'invalid', 'candidate sidecar without its pt/json'
    if G_.sha256(pt) != rec.get('pt_sha256') or G_.sha256(js) != rec.get('json_sha256'):
        return 'invalid', 'candidate files differ from their sidecar'
    return 'complete', rec


def _invalidate_candidate(cache, cn, wk, why):
    pt, js, sc = _cand_files(cache, cn); moved = []
    for p in [pt, js, sc, _intent_path(cache, cn)] + [q for rf in _roll_files(cache, cn) for q in (rf, _roll_bind(rf))]:
        if p.exists():
            moved += G_.invalidate(p, wk, why)
    _clear_intent(cache, cn)
    return moved


def recover_candidate(cache, cn, isha, wk):
    """OWNER-ONLY recovery of one candidate (the job holding this candidate's claim, or selfinal after every candidate
    job is done; never a sweep over other candidates). A pending commit record is completed iff every file it names is
    found (in the cache or in its staging directory) with the recorded hash; otherwise everything of this candidate is
    invalidated (kept with a reason). Unsealed pt/json (unknown provenance) are invalidated, never sealed. Returns
    'complete' or 'absent' (to be (re)trained)."""
    ip = _intent_path(cache, cn); pt, js, sc = _cand_files(cache, cn)
    if ip.exists():
        try:
            it = json.loads(ip.read_text())
        except (OSError, ValueError):
            it = None
        ok = it is not None and it.get('identity_sha') == isha and it.get('name') == cn
        if ok:
            src = Path(it['src'])
            for f, key in ((pt, 'pt_sha256'), (js, 'json_sha256'), (sc, 'sidecar_sha256')):
                if f.exists() and G_.sha256(f) == it[key]:
                    continue
                s_ = src / f.name
                if s_.exists() and G_.sha256(s_) == it[key]:
                    os.replace(s_, f); continue
                ok = False; break
        if ok:
            _clear_intent(cache, cn); shutil.rmtree(src, ignore_errors=True)       # the (now empty) staging directory
            print(cn, 'pending commit completed from its commit record', flush=True)
        else:
            _invalidate_candidate(cache, cn, wk, 'pending candidate commit cannot be verified against its commit record')
    st, why = candidate_status(cache, cn, isha)
    if st == 'complete':
        return 'complete'
    if st in ('unsealed', 'invalid', 'pending_commit'):
        _invalidate_candidate(cache, cn, wk, why)
    return 'absent'


def commit_candidate(cache, src, cn, isha, job=''):
    """Commit src/<cn>.{pt,json} into the cache. Commit point = the atomic write of cache/.commit/<cn>.json (hashes of the
    pt, json and the prepared sidecar + staging path); then the three files are moved and the record removed. Any
    interruption after the commit point is completed by recover_candidate, any interruption before it leaves only the
    staging directory (retrained)."""
    import uuid
    src = Path(src); cache = Path(cache); pt_s, js_s, sc_s = _cand_files(src, cn); pt, js, sc = _cand_files(cache, cn)
    rec = json.loads(js_s.read_text()); torch.load(pt_s, map_location='cpu')          # loadable before it can be committed
    if rec.get('name') != cn:
        raise ProvenanceError(f'candidate record name {rec.get("name")} != {cn}')
    token = uuid.uuid4().hex
    G_.atomic_write_json(sc_s, dict(schema=CAND_SCHEMA, name=cn, identity_sha=isha, pt_sha256=G_.sha256(pt_s), json_sha256=G_.sha256(js_s),
                                    lr=rec.get('lr'), iters=rec.get('iters'), commit_token=token, sealed_utc=G_.utc()))
    intent = dict(name=cn, identity_sha=isha, src=str(src), pt_sha256=G_.sha256(pt_s), json_sha256=G_.sha256(js_s),
                  sidecar_sha256=G_.sha256(sc_s), token=token, utc=G_.utc())
    G_.maybe_fault('before_commit', job)
    G_.check_fence(f'candidate {cn}')
    G_.atomic_write_json(_intent_path(cache, cn), intent)                                # COMMIT POINT
    G_.maybe_fault('cand_after_intent', job)
    os.replace(pt_s, pt); G_.maybe_fault('cand_after_pt', job)
    os.replace(js_s, js); G_.maybe_fault('cand_after_json', job)
    G_.maybe_fault('cand_before_sidecar', job)
    os.replace(sc_s, sc); G_.maybe_fault('cand_after_sidecar', job)
    _clear_intent(cache, cn)


def _roll_valid(cache, rf, cn):
    b = _roll_bind(rf); pt = _cand_files(cache, cn)[0]
    try:
        r = json.loads(b.read_text())
    except (OSError, ValueError):
        return False
    return r.get('pt_sha256') == (G_.sha256(pt) if pt.exists() else None) and r.get('roll_sha256') == G_.sha256(rf)


def _link(a, b):
    try:
        os.link(a, b)
    except OSError:
        shutil.copyfile(a, b)


def candidate_complete(cfg, out, name, cn):
    """Runner completion test of one candidate job (read-only)."""
    return candidate_status(sel_cache(cfg, out, name), cn, G_.sha_obj(sel_identity(cfg, out, name)))[0] == 'complete'


def stage_select(cfg, out, only=None, candidate=None):
    """candidate=(lr, iters): one candidate job (trained in its own staging directory, committed per candidate).
    candidate=None: the final selection (after every candidate job): stages verified candidates into a private directory,
    runs the unchanged selection rule there (edge expansion trains there), commits new candidates and their rollout scores
    one by one, then writes the selected net + manifest. Nothing of unknown provenance is ever sealed."""
    import uuid
    from h2hlib.kernels import _cand_name
    refuse_after_lock(out, 'select')
    C = Contract(out / 'contract'); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); wk = work(out)
    for name, mc in cfg['methods'].items():
        if only and name not in only:
            continue
        lock.check_method_names([name]); t0 = time.time(); ident = sel_identity(cfg, out, name); isha = G_.sha_obj(ident)
        cache = sel_cache(cfg, out, name); cache.mkdir(parents=True, exist_ok=True)
        idp = cache / 'IDENTITY.json'
        if not idp.exists() or json.loads(idp.read_text()) != json.loads(json.dumps(ident, default=G_._jdefault)):
            G_.atomic_write_json(idp, ident)
        if candidate is not None:
            cand = (float(candidate[0]), int(candidate[1])); cn = _cand_name(*cand); job = f'sel:{name}:{cn}'
            if recover_candidate(cache, cn, isha, wk) == 'complete':
                print(name, 'candidate already complete (sidecar verified)', cn, flush=True); continue
            data = C.training_data(mc['train_sizes'], quench=mc.get('train_on_quench', False))
            for dead in (wk / 'sel_tmp' / name).glob(f'{cn}.*'):      # staging of earlier attempts of THIS candidate (owner-only)
                shutil.rmtree(dead, ignore_errors=True)
            tmp = wk / 'sel_tmp' / name / f'{cn}.{uuid.uuid4().hex[:12]}'
            _, rec = select_and_train(factory_of(mc, C), data, mc['selection'], mc['seed'], mc.get('quench_fraction', .25), cache=tmp, only=cand)
            commit_candidate(cache, tmp, cn, isha, job)
            st, why = candidate_status(cache, cn, isha)
            if st != 'complete':
                raise ProvenanceError(f'{job}: candidate not complete after its commit: {why}')
            shutil.rmtree(tmp, ignore_errors=True)
            _timing(out, f'select_{name}_{cn}', time.time() - t0); print(name, 'candidate done', rec['name'], rec['val_nll'], flush=True); continue
        data = C.training_data(mc['train_sizes'], quench=mc.get('train_on_quench', False))
        stage = wk / 'sel_stage' / name / uuid.uuid4().hex[:12]; stage.mkdir(parents=True); sealed = []
        for cn in cand_names(cache):
            if recover_candidate(cache, cn, isha, wk) != 'complete':
                continue
            pt, js, _ = _cand_files(cache, cn); _link(pt, stage / pt.name); _link(js, stage / js.name); sealed.append(cn)
            for rf in _roll_files(cache, cn):
                if _roll_valid(cache, rf, cn):
                    shutil.copyfile(rf, stage / rf.name)
        net, rec = select_and_train(factory_of(mc, C), data, mc['selection'], mc['seed'], mc.get('quench_fraction', .25), cache=stage)
        for cn in sorted({p.name[:-3] for p in stage.glob('cand_*.pt')} - set(sealed)):       # trained in THIS call (expansion)
            commit_candidate(cache, stage, cn, isha, f'sel:{name}:{cn}')
        for rf in sorted(stage.glob('cand_*.roll_*.json')):
            cn = rf.name.split('.roll_')[0]; tgt = cache / rf.name
            if tgt.exists() and _roll_valid(cache, tgt, cn) and G_.sha256(tgt) == G_.sha256(rf):
                continue
            G_.check_fence(f'roll score {rf.name}')
            G_.atomic_write_text(tgt, rf.read_text())
            G_.atomic_write_json(_roll_bind(tgt), dict(pt_sha256=G_.sha256(_cand_files(cache, cn)[0]), roll_sha256=G_.sha256(tgt)))
        bad = [c['name'] for c in rec['candidates'] if candidate_status(cache, c['name'], isha)[0] != 'complete']
        if bad:
            raise ProvenanceError(f'{name}: selection used candidates that are not committed: {bad}')
        _timing(out, f'select_{name}', time.time() - t0)
        sel_path = pred / f'{name}_selection.json'
        G_.check_fence(f'selection {name}')
        G_.atomic_write_json(sel_path, dict(rec, selection_identity=ident, selection_identity_sha=isha))
        net_path = pred / f'net_{name}.pt'; G_.atomic_torch_save(net_path, net.state_dict())
        G_.atomic_write_json(pred / f'net_{name}.manifest.json', selection_manifest(cfg, out, name, rec, net, net_path, sel_path, ident))
        shutil.rmtree(stage, ignore_errors=True)
        print(name, 'selected', rec['chosen'], 'edges', rec['edge_flags_final'], 'net', G_.sha256(net_path)[:16], flush=True)


def _arch(net):
    sd = net.state_dict()
    return dict(n_params=int(sum(p.numel() for p in net.parameters())), state_shapes={k: list(v.shape) for k, v in sd.items()},
                hist=net.hist, ar=net.ar, rf=net.rf, centre=float(net.centre))


def selection_manifest(cfg, out, name, rec, net, net_path, sel_path, ident):
    mc = cfg['methods'][name]
    return dict(schema='potts_net_manifest_v1', method=name, seed=mc['seed'], variant=mc.get('variant', 'AR4-RF5'),
                hidden=mc.get('hidden', 64), arch=_arch(net), contract_id=contract_id(out / 'contract'),
                contract_seed=int(cfg['contract'].get('seed', 0)), train_sizes=list(mc['train_sizes']),
                train_on_quench=bool(mc.get('train_on_quench', False)), quench_fraction=float(mc.get('quench_fraction', .25)),
                split=rec.get('split'), split_sha256=G_.sha_obj(rec.get('split')), selection_cfg=mc['selection'],
                selection_cfg_sha256=G_.sha_obj(mc['selection']), chosen=rec['chosen'], initial_winner=rec['initial_winner'],
                edge_flags_initial=rec['edge_flags_initial'], expansion=rec['expansion'], edge_flags_final=rec['edge_flags_final'],
                n_candidates=len(rec['candidates']), selection_identity_sha=G_.sha_obj(ident), code=G_.code_sha(MODEL_CODE),
                torch=torch.__version__, device=DEV, compile=False, precision='float32',
                selection_record=str(Path(sel_path).name), selection_record_sha256=G_.sha256(sel_path),
                net_sha256=G_.sha256(net_path), created_utc=G_.utc(),
                sees='contract coarse frames (L in train_sizes) + quench frames if train_on_quench; no microscopic spins, no L > 24')


def verify_net(cfg, out, name, expected_sha=None):
    """the checkpoint is accepted only if its manifest binds it to THIS method/seed/architecture/contract/split/
    selection config/code and its file hash matches (not just the contract id). Returns the manifest."""
    pred = Path(out) / 'pred'; mc = cfg['methods'][name]; mpath = pred / f'net_{name}.manifest.json'; net = pred / f'net_{name}.pt'
    if not mpath.exists():
        raise ProvenanceError(f'{name}: no selection manifest {mpath.name}')
    man = json.loads(mpath.read_text()); bad = []
    sha = G_.sha256(net) if net.exists() else None
    if sha is None or man.get('net_sha256') != sha:
        bad.append('net file hash differs from the selection manifest')
    if expected_sha is not None and sha != expected_sha:
        bad.append(f'net hash {str(sha)[:12]} is not the registered {str(expected_sha)[:12]}')
    want = dict(method=name, seed=mc['seed'], variant=mc.get('variant', 'AR4-RF5'), hidden=mc.get('hidden', 64),
                train_sizes=list(mc['train_sizes']), train_on_quench=bool(mc.get('train_on_quench', False)),
                quench_fraction=float(mc.get('quench_fraction', .25)), selection_cfg=mc['selection'], compile=False)
    bad += [f'{k} differs ({man.get(k)!r} != {v!r})' for k, v in want.items() if man.get(k) != v]
    if man.get('contract_id') != contract_id(Path(out) / 'contract'):
        bad.append('selected on a different contract')
    if man.get('code') != G_.code_sha(MODEL_CODE):
        bad.append('model/selection code changed since selection')
    sp = pred / f'{name}_selection.json'
    if not sp.exists() or G_.sha256(sp) != man.get('selection_record_sha256'):
        bad.append('selection record missing or changed')
    elif man.get('selection_identity_sha') != G_.sha_obj(sel_identity(cfg, out, name)):
        bad.append('selection identity (contract/split/arch/seed/code/device) differs')
    if bad:
        raise ProvenanceError(f'{name}: ' + '; '.join(bad))
    return man


def load_net(cfg, out, name, expected_sha=None):
    man = verify_net(cfg, out, name, expected_sha)
    C = Contract(Path(out) / 'contract', verify=False); net = factory_of(cfg['methods'][name], C)()
    if _arch(net)['state_shapes'] != man['arch']['state_shapes']:
        raise ProvenanceError(f'{name}: architecture differs from the manifest')
    net.load_state_dict(torch.load(Path(out) / 'pred' / f'net_{name}.pt', map_location=DEV)); net.eval()
    return net, man


def eval_grid(out):
    g = json.loads((out / 'pred' / 'eval_grid.json').read_text())['grid']; return {int(L): v for L, v in g.items()}


# ------------------------------------------------------------------------------------------------ rollouts
def roll_identity(cfg, out, name, L, man, Gd=None):
    tg = cfg['targets']; Gd = eval_grid(out) if Gd is None else Gd
    return dict(schema='potts_eq_rollout_v1', method=name, net_sha256=man['net_sha256'],
                net_manifest_sha256=G_.sha256(Path(out) / 'pred' / f'net_{name}.manifest.json'), contract_id=man['contract_id'],
                L=int(L), Ts=[float(t) for t in Gd[int(L)]], chains=tg['chains'], burn=tg['burn'][str(L)], nrec=tg['nrec'][str(L)],
                rng=['roll', name, int(L)], kind='emu', code=G_.code_sha(ROLL_CODE), device=DEV, torch=torch.__version__,
                compile=False, precision='float32')


def stage_kernels(cfg, out, only=None, sizes=None, ckpt_every_s=900., ckpt_every_steps=None):
    refuse_after_lock(out, 'kernels')
    tg = cfg['targets']; Gd = eval_grid(out); wk = work(out)
    for name in cfg['methods']:
        if only and name not in only:
            continue
        net, man = load_net(cfg, out, name)
        for L in tg['sizes']:
            if sizes and int(L) not in [int(s) for s in sizes]:
                continue
            f = out / 'pred' / f'{name}_L{L}.npz'; ident = roll_identity(cfg, out, name, L, man, Gd); job = f'eq:{name}:L{L}'
            if G_.ensure_or_invalidate(f, ident, wk):
                print(job, 'complete (sidecar verified), skipped', flush=True); continue
            ck = G_.Ckpt(wk / 'ckpt' / f'{name}_L{L}.ckpt', ident, wk, ckpt_every_s, ckpt_every_steps, job); t0 = time.time()
            c = eq_curve('emu', net, L, Gd[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], name, ckpt=ck, job=job)
            dt = time.time() - t0
            G_.write_output(f, dict(Ts=np.asarray(Gd[L]), **c), ident, extra=dict(steps=tg['burn'][str(L)] + tg['nrec'][str(L)],
                            wall_s=dt, checkpoint_saves=ck.saves, checkpoint_io_s=ck.io_s), job=job)
            ck.done(); _timing(out, f'roll_{name}_L{L}', dt); print(job, f'{dt:.0f}s', flush=True)


def expected_predictions(cfg):
    r = ['pred/classical_info.json', 'pred/gpfss.json', 'pred/gpfss_points.npz', 'pred/eval_grid.json']
    for n in cfg['methods']:
        r += [f'pred/net_{n}.pt', f'pred/net_{n}.manifest.json', f'pred/{n}_selection.json']
        r += [f'pred/{n}_L{L}.npz' for L in cfg['targets']['sizes']] + [f'pred/{n}_L{L}.npz.sidecar.json' for L in cfg['targets']['sizes']]
    return r


def verify_predictions(cfg, out):
    """Everything the lock will freeze must be bound to its parents NOW: net manifests, rollout sidecars."""
    bad = []; Gd = eval_grid(out)
    stray = [str(p) for p in (out / 'pred').rglob('*') if p.name.startswith('.') or p.name.endswith(('.tmp', '.ckpt'))]
    if stray:
        bad.append(f'temporary/checkpoint files under pred/: {stray[:3]}')
    if json.loads((out / 'pred' / 'classical_info.json').read_text()).get('contract_id') != contract_id(out / 'contract'):
        bad.append('classical predictions were made on a different contract')
    for n in cfg['methods']:
        try:
            man = verify_net(cfg, out, n)
        except ProvenanceError as e:
            bad.append(str(e)); continue
        for L in cfg['targets']['sizes']:
            ok, why = G_.check_output(out / 'pred' / f'{n}_L{L}.npz', roll_identity(cfg, out, n, L, man, Gd))
            if not ok:
                bad.append(f'{n}_L{L}: {why}')
    if bad:
        raise ProvenanceError('refusing to lock: ' + ' | '.join(bad))
    return True


def lock_ledgers(out):
    return [Path(out) / 'LOCK_LEDGER.txt'] + ([TASK_LEDGER()] if TASK_LEDGER() else [])


def lock_done(out):
    """Runner completion test of eq:lock / proto:lock (read-only): LOCK.json exists, parses,
    has the lock schema, every hash it records matches the file it covers (predictions, unlocked predictions, config,
    code, artifacts = lock.verify's preflight keys) and the ledgers carry exactly its current digest. Unreadable
    (truncated) or tampered -> False."""
    out = Path(out); lp = out / 'LOCK.json'
    if not lp.exists() or G_.unreadable_json(lp) is not None:
        return False
    if json.loads(lp.read_text()).get('schema') != 'h2h_lock_v2':
        return False
    v = lock.verify(lp, out, CHECK_CODE)
    return not any(v[k] for k in lock.PREFLIGHT_KEYS)


def prepare_lock(out, what):
    """Before calling the frozen lock.create (the ONLY recovery path for LOCK.json): an existing LOCK.json
    that does not parse (crash inside its create-once write) is quarantined to work/invalidated/ with a reason record;
    a LOCK.json that parses is never touched. A parseable, verified lock whose ledger entry is missing (crash between the
    lock write and the ledger append) gets its ledger entry repaired; returns True in that case (nothing left to do)."""
    out = Path(out); lp = out / 'LOCK.json'
    if G_.quarantine_unreadable_json(lp, work(out), f'{what} LOCK.json') is not None:
        print(f'{what}: truncated LOCK.json quarantined (work/invalidated), relocking', flush=True); return False
    if not lp.exists():
        return False
    v = lock.verify(lp, out, CHECK_CODE); d = v['lock_sha256']
    if any(v[k] for k in lock.PREFLIGHT_KEYS if k != 'ledger_problems'):
        raise RuntimeError(f'{what}: LOCK.json exists but does not verify against the current files: '
                           + json.dumps({k: v[k] for k in lock.PREFLIGHT_KEYS if v[k]})[:600])
    rec = json.loads(lp.read_text())
    for lg in rec.get('ledgers', []):
        ents = lock._ledger_entries(lg, lp.resolve())
        if ents == []:
            Path(lg).parent.mkdir(parents=True, exist_ok=True)
            with open(lg, 'a') as f:
                f.write(f"{rec['created_utc']} {d} {lp.resolve()}\n")
            print(f'{what}: ledger entry repaired in {lg}', flush=True)
        elif ents != [d]:
            raise RuntimeError(f'{what}: ledger {lg} has entries {ents} for this lock, current digest {d}')
    return True


def stage_lock(cfg, out, cfg_path):
    if prepare_lock(out, 'eq lock'):
        print('LOCK verified (already locked)', flush=True); return
    verify_predictions(cfg, out)
    code = [str(p) for p in CODE] + [str(out / 'contract' / 'contract.json')]
    G_.check_fence('EQ lock')
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], code, cfg_path, ['truth/**'], note=cfg.get('lock_note', ''),
                         task_ledger=TASK_LEDGER(), artifact_dirs=[out / 'contract'], required=expected_predictions(cfg))
    G_.maybe_fault('after_lock', 'eq')
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


# ------------------------------------------------------------------------------------------------ truth
TRUTH_RULE = ('one-time stationarity extension (prereg sec. 10 iii): pass 1 = burn + nrec for every cell; cells whose '
              'pass-1 status (h2hlib.stationarity.eq_diagnostics, cfg tolerances, truth arrays only) is nonstationary are '
              'extended ONCE by APPENDING nrec blocks to the same chains (pass-1 final micro state and generator state '
              'continued; batch = extended cells only); the extended cell record is 2 nrec (halves = pass-1 record vs '
              'extension); a cell still nonstationary after the extension is UNAVAILABLE (excluded from scoring by the '
              'unchanged scorer gate, counted). Non-extended cells keep their pass-1 values. Decided before, and '
              'independent of, any method output; the truth manifest is written only after this procedure.')


def digest_override(out):
    return LOCK_DIGESTS.get(str(Path(out).resolve()))


def lock_digest(out):
    """Digest bound into the truth: --lock-digest override, else sha256 of LOCK.json."""
    return digest_override(out) or lock.current_sha(Path(out) / 'LOCK.json')


def _truth_prelude(cfg, out):
    if not digest_override(out) and not (out / 'LOCK.json').exists():
        raise RuntimeError('truth requires LOCK.json (or --lock-digest)')
    tm = out / 'truth' / 'TRUTH_MANIFEST.json'
    if G_.quarantine_unreadable_json(tm, work(out), 'TRUTH_MANIFEST.json') is not None:      # crash inside its write
        print('truth: truncated TRUTH_MANIFEST.json quarantined (work/invalidated); the truth stage may finish again', flush=True)
    if tm.exists():
        raise RuntimeError('truth already finalized (TRUTH_MANIFEST.json exists): refusing to regenerate')
    if not digest_override(out):
        lock.preflight(out / 'LOCK.json', out, CHECK_CODE)
    return truth_ctx(out)


def truth_ctx(out):
    """(lock digest, truth RNG tag, locked evaluation grid) without the full preflight (cheap; runner completion checks)."""
    d = lock_digest(out)
    if digest_override(out) and not (out / 'LOCK.json').exists():
        g = json.loads((out / 'pred' / 'eval_grid.json').read_text())
    else:
        g = lock.Locked(out / 'LOCK.json', out).json('pred/eval_grid.json')
    Gd = {int(L): v for L, v in g['grid'].items()}
    return d, f'truth|{d[:16]}', Gd


def _truth_paths(out, L):
    w = work(out) / 'truth'
    return w / f'pass1_L{L}.npz', w / f'pass1_L{L}.state.pt', w / f'ext_L{L}.npz'


def pass1_identity(cfg, d, tag, Gd, L):
    tg = cfg['targets']
    return dict(schema='potts_eq_truth_pass1_v1', lock_sha=d, L=int(L), Ts=[float(t) for t in Gd[int(L)]], chains=tg['chains'],
                burn=tg['burn'][str(L)], nrec=tg['nrec'][str(L)], rng=['roll', tag, int(L)], code=G_.code_sha(ROLL_CODE),
                device=DEV, torch=torch.__version__)


def _access(out, cfg):
    roots = [out] + ([BASE / cfg['eq_run']] if cfg.get('eq_run') else [])
    return G_.AccessLog(roots)


def _log_access(out, name, files):
    G_.atomic_write_json(work(out) / 'truth' / f'access_{name}.json', dict(files=files, utc=G_.utc()))


def pass1_bundle_tag(cfg, d, tag, Gd, L):
    """What a pass-1 state must declare about itself (stored inside the state file)."""
    tg = cfg['targets']
    return dict(schema='potts_pass1_state_v1', identity_sha=G_.sha_obj(pass1_identity(cfg, d, tag, Gd, L)), L=int(L), chains=int(tg['chains']),
                nT=len(Gd[int(L)]), nrec=int(tg['nrec'][str(L)]))


_P1_MEMO = {}


def verify_pass1_bundle(cfg, out, L, ctx=None):
    """READ-ONLY verification of the pass-1 parent bundle of size L: the NPZ is the committed output of
    the CURRENT pass-1 identity (lock / grid / chains / burn / nrec / RNG / code); the state file exists and its sha256 is
    the one RECORDED in the NPZ sidecar at pass-1 time (never a hash recomputed from whatever state is present now); the
    state declares this pass-1 identity, L, chains, nT, nrec; the generator state, microscopic state and float64
    accumulators have the expected types/shapes; and the accumulators reproduce the pass-1 NPZ arrays exactly.
    Returns (p1 arrays, state, recorded state sha256). Raises ProvenanceError otherwise. Used by the runner completion
    tests, truth_decide, the decision verifier, truth_extend and truth_finalize."""
    d, tag, Gd = ctx or truth_ctx(out); tg = cfg['targets']; L = int(L); f, sf, _ = _truth_paths(out, L)
    ok, why = G_.check_output(f, pass1_identity(cfg, d, tag, Gd, L))
    if not ok:
        raise ProvenanceError(f'pass 1 L{L}: {why}')
    rec_sha = json.loads(G_.sidecar_of(f).read_text()).get('state_sha256')
    if not sf.exists():
        raise ProvenanceError(f'pass 1 L{L}: state file missing')
    ssha = G_.sha256(sf)
    if not isinstance(rec_sha, str) or ssha != rec_sha:
        raise ProvenanceError(f'pass 1 L{L}: state sha256 {ssha[:12]} differs from the one recorded at pass 1 ({str(rec_sha)[:12]})')
    fsha = G_.sha256(f); key = (str(f), fsha, ssha, G_.sha_obj(pass1_bundle_tag(cfg, d, tag, Gd, L)))
    if key in _P1_MEMO:
        return _P1_MEMO[key]
    st = torch.load(sf, map_location='cpu', weights_only=False); want = pass1_bundle_tag(cfg, d, tag, Gd, L)
    if not isinstance(st, dict) or st.get('bundle') != want:
        raise ProvenanceError(f'pass 1 L{L}: the state does not declare this pass-1 identity / L / chains / nT / nrec')
    B = want['nT'] * want['chains']; bad = []
    if int(st.get('nrec', -1)) != want['nrec']:
        bad.append('nrec')
    x = st.get('x')
    if not (torch.is_tensor(x) and x.dtype == torch.int8 and tuple(x.shape) == (B, L, L)):
        bad.append('microscopic state shape/dtype')
    g = st.get('g')
    if not (torch.is_tensor(g) and g.dtype == torch.uint8 and g.dim() == 1 and g.numel() > 0):
        bad.append('generator state')
    acc = st.get('acc') or {}
    if set(acc) != set(ACC_KEYS) or any(not (torch.is_tensor(acc[k]) and acc[k].dtype == torch.float64 and tuple(acc[k].shape) == (B,)) for k in ACC_KEYS):
        bad.append('accumulator keys/shapes/dtypes')
    if bad:
        raise ProvenanceError(f'pass 1 L{L}: state fields inconsistent: {bad}')
    p1 = dict(np.load(f)); o = acc_out(acc, want['nrec'], (want['nT'], want['chains']))
    diff = [k for k in o if k not in p1 or not np.array_equal(o[k], p1[k], equal_nan=True)]
    if diff:
        raise ProvenanceError(f'pass 1 L{L}: state accumulators do not reproduce the pass-1 output ({diff})')
    if len(_P1_MEMO) > 8:
        _P1_MEMO.clear()
    _P1_MEMO[key] = (p1, st, ssha)
    return p1, st, ssha


def stage_truth_pass1(cfg, out, sizes=None, ckpt_every_s=900., ckpt_every_steps=None):
    d, tag, Gd = _truth_prelude(cfg, out); tg = cfg['targets']; wk = work(out)
    for L in tg['sizes']:
        if sizes and int(L) not in [int(s) for s in sizes]:
            continue
        f, sf, _ = _truth_paths(out, L); ident = pass1_identity(cfg, d, tag, Gd, L); job = f'truth:pass1:L{L}'
        try:
            verify_pass1_bundle(cfg, out, L, (d, tag, Gd)); print(job, 'complete (bundle verified), skipped', flush=True); continue
        except ProvenanceError as e:
            if f.exists() or sf.exists() or G_.sidecar_of(f).exists():
                for p in (f, sf):
                    if p.exists() or G_.sidecar_of(p).exists():
                        G_.invalidate(p, wk, f'pass-1 bundle rejected: {e}')
        with _access(out, cfg) as acc:
            ck = G_.Ckpt(wk / 'ckpt' / f'truth_pass1_L{L}.ckpt', ident, wk, ckpt_every_s, ckpt_every_steps, job); t0 = time.time()
            c, state = eq_curve('truth', None, L, Gd[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], tag, ckpt=ck, job=job,
                                return_state=True)
        state = dict(state, bundle=pass1_bundle_tag(cfg, d, tag, Gd, L))
        G_.check_fence(f'pass-1 state L{L}')
        G_.atomic_torch_save(sf, state)
        G_.write_output(f, dict(Ts=np.asarray(Gd[L]), **c), ident, extra=dict(state_sha256=G_.sha256(sf), state_bundle=state['bundle'],
                        wall_s=time.time() - t0, checkpoint_saves=ck.saves), job=job)
        ck.done(); _log_access(out, f'pass1_L{L}', acc.files); _timing(out, f'truth_L{L}', time.time() - t0)
        print(job, f'{time.time() - t0:.0f}s', flush=True)


def _diag_summary(diag, Ts):
    return [dict(T=float(T), status=c['status'], point=c['point'], ci={k: list(v) for k, v in c['ci'].items()}) for T, c in zip(Ts, diag['cells'])]


DECISION_KEYS = ('schema', 'lock_sha', 'rule', 'stationarity', 'sizes', 'code')
_DIAG_MEMO = {}


def _diag(p1, stat, key):
    k = (key, G_.sha_obj(stat))
    if k not in _DIAG_MEMO:
        if len(_DIAG_MEMO) > 8:
            _DIAG_MEMO.clear()
        _DIAG_MEMO[k] = eq_diagnostics(p1, stat)
    return _DIAG_MEMO[k]


def expected_decision(cfg, out, ctx=None):
    """READ-ONLY recomputation of the extension decision from the verified pass-1 bundles and the FIXED rule:
    current lock, TRUTH_RULE, cfg stationarity tolerances, code hashes, and per size the pass-1 hashes, statuses,
    the exact nonstationary cell list and its temperatures."""
    d, tag, Gd = ctx or truth_ctx(out); tg = cfg['targets']
    dec = dict(schema='potts_truth_extension_decision_v2', lock_sha=d, rule=TRUTH_RULE, stationarity=cfg.get('stationarity'), sizes={})
    for L in tg['sizes']:
        p1, _, ssha = verify_pass1_bundle(cfg, out, L, (d, tag, Gd)); f = _truth_paths(out, L)[0]; fsha = G_.sha256(f)
        diag = _diag(p1, cfg.get('stationarity'), fsha)
        ext = [i for i, s in enumerate(diag['status']) if s == 'nonstationary']
        dec['sizes'][str(L)] = dict(pass1_sha256=fsha, pass1_state_sha256=ssha, status=diag['status'], extend_cells=ext,
                                    extend_T=[float(Gd[int(L)][i]) for i in ext], cells=_diag_summary(diag, Gd[int(L)]))
    dec['code'] = G_.code_sha([H2HLIB / 'stationarity.py', Path(__file__).resolve()])
    return dec


def _canon_rt(x):
    return G_.canon(json.loads(json.dumps(x, default=G_._jdefault)))


def verify_decision(cfg, out, ctx=None):
    """READ-ONLY check of the recorded extension decision against expected_decision (lock, rule, stationarity cfg, code,
    exact per-size cell sets / temperatures / statuses / pass-1 hashes). Returns (decision, sha256 of the file). Raises
    ProvenanceError naming what differs. Used by the runner completion tests, truth_decide, truth_extend, truth_finalize."""
    p = work(out) / 'truth' / 'extension_decision.json'
    if not p.exists():
        raise ProvenanceError('truth extension decision missing (run truth_decide)')
    try:
        dec = json.loads(p.read_text())
    except ValueError as e:
        raise ProvenanceError(f'extension decision unreadable: {e}') from e
    exp = expected_decision(cfg, out, ctx)
    bad = [k for k in DECISION_KEYS if _canon_rt(dec.get(k)) != _canon_rt(exp[k])]
    if 'sizes' in bad and isinstance(dec.get('sizes'), dict):
        bad += [f'sizes[{L}].{k}' for L in sorted(set(dec['sizes']) | set(exp['sizes']))
                for k in ('extend_cells', 'extend_T', 'status', 'pass1_sha256', 'pass1_state_sha256', 'cells')
                if _canon_rt((dec['sizes'].get(L) or {}).get(k)) != _canon_rt((exp['sizes'].get(L) or {}).get(k))]
    if bad:
        raise ProvenanceError(f'extension decision differs from its recomputation from pass 1 + the fixed rule: {bad}')
    return dec, G_.sha256(p)


def stage_truth_decide(cfg, out):
    """Pass-1 diagnosis -> which cells are extended. Written once (exclusive); a rerun must reproduce it exactly."""
    d, tag, Gd = _truth_prelude(cfg, out); p = work(out) / 'truth' / 'extension_decision.json'
    if G_.quarantine_unreadable_json(p, work(out), 'extension decision') is not None:       # unreadable / foreign file
        print('truth_decide: unreadable extension_decision.json quarantined; recomputing', flush=True)
    if p.exists():
        try:
            old, _ = verify_decision(cfg, out, (d, tag, Gd))
        except ProvenanceError as e:
            raise RuntimeError(f'truth_decide: recomputed decision differs from the recorded one (refusing): {e}') from e
        print('truth_decide: recorded decision reproduced', flush=True); return old
    with _access(out, cfg) as acc:
        dec = expected_decision(cfg, out, (d, tag, Gd))
    dec['files_opened'] = acc.files
    G_.assert_no_method_outputs(acc.files, [out / 'pred'], allowed=[out / 'pred' / 'eval_grid.json'])
    G_.check_fence('extension decision')
    G_.exclusive_write_json(p, dec)                                                         # create-once + crash-safe
    print('truth_decide:', {L: v['extend_cells'] for L, v in dec['sizes'].items()}, flush=True); return dec


def ext_identity(cfg, d, tag, Gd, L, dec_sha, state_sha, cells):
    tg = cfg['targets']
    return dict(schema='potts_eq_truth_ext_v1', lock_sha=d, L=int(L), cells=cells, nrec=tg['nrec'][str(L)], chains=tg['chains'],
                decision_sha256=dec_sha, pass1_state_sha256=state_sha, rng='pass-1 generator continued', code=G_.code_sha(ROLL_CODE),
                device=DEV, torch=torch.__version__)


def ext_done(cfg, out, L):
    """Runner completion test of eq:truth_ext:L<L> (read-only): verified decision + verified pass-1 bundle + extension
    output committed for exactly that decision / recorded state."""
    ctx = truth_ctx(out); dec, dsha = verify_decision(cfg, out, ctx); cells = dec['sizes'][str(L)]['extend_cells']
    if not cells:
        return True
    _, _, ssha = verify_pass1_bundle(cfg, out, L, ctx)
    return G_.check_output(_truth_paths(out, L)[2], ext_identity(cfg, *ctx, L, dsha, ssha, cells))[0]


def stage_truth_extend(cfg, out, sizes=None, ckpt_every_s=900., ckpt_every_steps=None):
    d, tag, Gd = _truth_prelude(cfg, out); dec, dsha = verify_decision(cfg, out, (d, tag, Gd)); tg = cfg['targets']; wk = work(out)
    for L in tg['sizes']:
        cells = dec['sizes'][str(L)]['extend_cells']
        if not cells or (sizes and int(L) not in [int(s) for s in sizes]):
            continue
        _, state, ssha = verify_pass1_bundle(cfg, out, L, (d, tag, Gd))
        f, sf, fe = _truth_paths(out, L); ident = ext_identity(cfg, d, tag, Gd, L, dsha, ssha, cells); job = f'truth:ext:L{L}'
        if G_.ensure_or_invalidate(fe, ident, wk):
            print(job, 'complete, skipped', flush=True); continue
        with _access(out, cfg) as acc:
            ck = G_.Ckpt(wk / 'ckpt' / f'truth_ext_L{L}.ckpt', ident, wk, ckpt_every_s, ckpt_every_steps, job); t0 = time.time()
            sums = eq_extend(L, Gd[L], tg['chains'], cells, state, tg['nrec'][str(L)], ckpt=ck, job=job)
        G_.write_output(fe, {k: v.numpy() for k, v in sums.items()}, ident, extra=dict(wall_s=time.time() - t0), job=job)
        ck.done(); _log_access(out, f'ext_L{L}', acc.files); _timing(out, f'truth_ext_L{L}', time.time() - t0)
        print(job, cells, f'{time.time() - t0:.0f}s', flush=True)


def expected_truth(cfg):
    return [f'truth/eq_L{L}.npz' for L in cfg['targets']['sizes']] + ['truth/TRUTH_PROCEDURE.json']


def stage_truth_finalize(cfg, out):
    ctx = _truth_prelude(cfg, out); d, tag, Gd = ctx; dec, dsha = verify_decision(cfg, out, ctx); tg = cfg['targets']
    tr = out / 'truth'; tr.mkdir(exist_ok=True)
    proc = dict(schema='potts_truth_procedure_v1', lock_sha=d, rule=TRUTH_RULE, decision_sha256=dsha, decision=dec, sizes={})
    accessed = []; arrays = {}
    for L in tg['sizes']:
        f, sf, fe = _truth_paths(out, L); cells = dec['sizes'][str(L)]['extend_cells']; ch = tg['chains']; n1 = tg['nrec'][str(L)]
        p1arr, state, ssha = verify_pass1_bundle(cfg, out, L, ctx)
        p1 = dec['sizes'][str(L)]['status']
        if cells != [i for i, s in enumerate(p1) if s == 'nonstationary']:
            raise ProvenanceError(f'truth_finalize: L{L} extended cells are not exactly the pass-1 nonstationary cells')
        res = {k: np.array(v) for k, v in p1arr.items()}
        nT = len(Gd[L]); nrec_cell = np.full(nT, n1); extended = np.zeros(nT, bool)
        if cells:
            ok, why = G_.check_output(fe, ext_identity(cfg, d, tag, Gd, L, dsha, ssha, cells))
            if not ok:
                raise RuntimeError(f'truth_finalize: extension L{L} incomplete: {why}')
            e = dict(np.load(fe)); idx = np.concatenate([np.arange(c * ch, (c + 1) * ch) for c in cells])
            a = {k: state['acc'][k].numpy()[idx] for k in ACC_KEYS}
            comb = {k: torch.as_tensor(a[k] + e[k]) for k in ('m2', 'm4', 'ma', 'ec')}
            comb.update(h1=torch.as_tensor(a['m2']), h2=torch.as_tensor(e['m2']), q1=torch.as_tensor(a['m4']), q2=torch.as_tensor(e['m4']))
            o = acc_out(comb, 2 * n1, (len(cells), ch))
            for k, v in o.items():
                res[k][cells] = v
            nrec_cell[cells] = 2 * n1; extended[cells] = True
        diag = eq_diagnostics(res, cfg.get('stationarity'))
        for i in range(nT):
            if not extended[i] and diag['status'][i] != p1[i]:
                raise RuntimeError(f'truth_finalize: L{L} cell {i} changed status without extension')
        unavailable = [i for i in range(nT) if extended[i] and diag['status'][i] == 'nonstationary']
        arrays[L] = dict(**res, lock_sha=d, nrec_cell=nrec_cell, extended=extended, unavailable=np.isin(np.arange(nT), unavailable))
        proc['sizes'][str(L)] = dict(extended_cells=cells, extended_T=[float(Gd[L][i]) for i in cells], unavailable_cells=unavailable,
                                     unavailable_T=[float(Gd[L][i]) for i in unavailable], final_status=diag['status'],
                                     pass1_sha256=G_.sha256(f), pass1_state_sha256=ssha, extension_sha256=G_.sha256(fe) if cells else None,
                                     n_nonstationary_pass1=sum(s == 'nonstationary' for s in p1), n_unavailable=len(unavailable))
    for p in sorted((work(out) / 'truth').glob('access_*.json')):
        accessed += json.loads(p.read_text())['files']
    accessed = sorted(set(accessed) | set(dec.get('files_opened', [])))
    G_.assert_no_method_outputs(accessed, [out / 'pred'], allowed=[out / 'pred' / 'eval_grid.json'])
    proc['files_opened_during_truth'] = accessed
    proc['method_outputs_opened'] = []
    proc['finalized_utc'] = G_.utc()
    G_.check_fence('truth finalize')
    for L, arr in arrays.items():                      # every check passed before the first truth file is written
        G_.atomic_savez(tr / f'eq_L{L}.npz', **arr)
    G_.atomic_write_json(tr / 'TRUTH_PROCEDURE.json', proc)
    G_.check_fence('truth manifest')
    ms = lock.write_truth_manifest(out, expected_truth(cfg), d, digest_source='override' if digest_override(out) else 'lock')
    print('truth ok', tag, 'manifest', ms[:16], {L: v['unavailable_cells'] for L, v in proc['sizes'].items()}, flush=True)


def truth_final_done(cfg, out):
    """Runner completion test of eq:truth_final (read-only): the truth manifest verifies against the current lock, and
    the truth procedure record was made from the CURRENT verified extension decision."""
    out = Path(out)
    if not (out / 'truth' / 'TRUTH_MANIFEST.json').exists():
        return False
    if not lock.verify_truth_manifest(out, lock_digest(out))['ok']:
        return False
    _, dsha = verify_decision(cfg, out)
    return json.loads((out / 'truth' / 'TRUTH_PROCEDURE.json').read_text()).get('decision_sha256') == dsha


def stage_truth(cfg, out, **kw):
    stage_truth_pass1(cfg, out, **kw); stage_truth_decide(cfg, out); stage_truth_extend(cfg, out, **kw); stage_truth_finalize(cfg, out)


# ------------------------------------------------------------------------------------------------ score
def support_block(gp, truth_status, sizes, min_support=MIN_SUPPORT):
    """GP-FSS support on the common region, from the PRE-LOCK GP status codes (0 ok, 1 outside_support, 2 failed)
    and finite predictions. Common region = GP promised (not outside_support) & truth not nonstationary (every rollout
    method promises the whole grid). n_finite_both counts cells where BOTH m2 and U4 are finite (a cell with either one
    non-finite carries the frozen scorer's failure penalty, which is kept, but it is not a supported prediction)."""
    out = {}
    for L in sizes:
        st = np.asarray(gp[f'status_L{L}']); prom = np.asarray(gp[f'promised_L{L}'], bool)
        tok = np.array([s != 'nonstationary' for s in truth_status[f'L{L}']]); com = prom & tok
        fm, fu = np.isfinite(np.asarray(gp[f'm2_L{L}'], float)), np.isfinite(np.asarray(gp[f'U4_L{L}'], float))
        nb = int((com & fm & fu).sum())
        out[f'L{L}'] = dict(n_grid=int(len(st)), n_gp_ok=int((st == 0).sum()), n_outside_support=int((st == 1).sum()),
                            n_failed_in_support=int((st == 2).sum()), n_promised=int(prom.sum()), n_truth_nonstationary=int((~tok).sum()),
                            n_common=int(com.sum()), n_finite_m2=int((com & fm).sum()), n_finite_U4=int((com & fu).sum()),
                            n_finite_both=nb, min_support=min_support,
                            status='ok' if nb >= min_support else 'insufficient_support')
    return out


def scorer_code_sha(code=None):
    return {str(p): G_.sha256(p) for p in (code or SCORER_CODE)}


def stage_score(cfg, out):
    v = lock.verify(out / 'LOCK.json', out, CHECK_CODE); tm = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tm['ok']:
        raise RuntimeError(f'integrity failed: {json.dumps(v)[:600]} {tm}')
    P = lock.Locked(out / 'LOCK.json', out); tg = cfg['targets']; Gd = eval_grid(out); Ls = tg['sizes']
    truth = {L: dict(np.load(out / 'truth' / f'eq_L{L}.npz')) for L in Ls}
    gp = P.npz('pred/gpfss_points.npz')
    methods = {n: {L: P.npz(f'pred/{n}_L{L}.npz') for L in Ls} for n in cfg['methods']}
    methods['gpfss'] = {L: dict(m2=gp[f'm2_L{L}'], U4=gp[f'U4_L{L}']) for L in Ls}
    promised = {'gpfss': {L: gp[f'promised_L{L}'] for L in Ls}}
    ev = P.json('pred/eval_grid.json'); cross = {tuple(map(int, k.split('_'))): v for k, v in ev['cross'].items()}
    ref = cfg['score_ref']; xp = [('gpfss', n) for n in cfg['methods'] if n != ref]
    res = score_eq({L: Gd[L] for L in Ls}, truth, methods, cross_T=cross, focus=tg.get('focus_T'), nb=cfg.get('nboot', 1000),
                   ref=ref, promised=promised, broad=ev['broad'], penalty=cfg.get('penalty'), stationarity=cfg.get('stationarity'),
                   extra_pairs=xp)
    tstat = {k: v['truth_status'] for k, v in res['per_T'].items()}
    proc = json.loads((out / 'truth' / 'TRUTH_PROCEDURE.json').read_text())
    for L in Ls:
        if proc['sizes'][str(L)]['final_status'] != tstat[f'L{L}']:
            raise RuntimeError(f'L{L}: scorer truth statuses differ from the truth procedure record')
    res['support'] = support_block(gp, tstat, Ls)
    res['truth_procedure'] = {L: {k: v[k] for k in ('extended_cells', 'unavailable_cells', 'n_nonstationary_pass1', 'n_unavailable')}
                              for L, v in proc['sizes'].items()}
    res['integrity'] = dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tm['manifest_sha256'], scorer_sha256=scorer_code_sha())
    res['sign_convention'] = ('deltas_vs_ref[gpfss] = E_gpfss - E_ref and pair_contrasts gpfss__vs__emu_sk = E_gpfss - E_emu_sk: '
                              'both are Delta_HH (positive favours the emulator)')
    G_.atomic_write_json(out / 'score.json', res); write_binding(out, v['lock_sha256'], tm['manifest_sha256'])
    print(json.dumps(dict(deltas=res['deltas_vs_ref'].get('gpfss'), support=res['support'], truth_stationarity=res['truth_stationarity']),
                     default=float)[:3000], flush=True)


def write_binding(out, lock_sha, tm_sha, code=None):
    G_.atomic_write_json(out / 'SCORE_BINDING.json', dict(schema='potts_score_binding_v1', score_sha256=G_.sha256(out / 'score.json'),
                         lock_sha256=lock_sha, truth_manifest_sha256=tm_sha, cfg_sha256=G_.sha256(out / 'cfg_effective.json'),
                         scorer_sha256=scorer_code_sha(code), created_utc=G_.utc()))


def verify_binding(out, code=None):
    """Current integrity of a scored run (used by decide): lock verify (incl. truth checks), truth manifest, and the
    binding of score.json to this lock / truth manifest / config / scorer code. Returns (ok, problems)."""
    out = Path(out); prob = []
    for f in ('LOCK.json', 'score.json', 'SCORE_BINDING.json', 'cfg_effective.json'):
        if not (out / f).exists():
            prob.append(f'missing {f}')
    if prob:
        return False, prob
    v = lock.verify(out / 'LOCK.json', out, CHECK_CODE)
    if not v['ok']:
        prob.append('lock verify failed: ' + json.dumps({k: v[k] for k in v if v[k] and k not in ('lock_sha256', 'created_utc', 'n_predictions', 'truth_files', 'ok')})[:400])
    tm = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not tm['ok']:
        prob.append(f'truth manifest: {tm}')
    b = json.loads((out / 'SCORE_BINDING.json').read_text()); s = json.loads((out / 'score.json').read_text())
    checks = dict(score_sha256=G_.sha256(out / 'score.json'), lock_sha256=v['lock_sha256'], truth_manifest_sha256=tm.get('manifest_sha256'),
                  cfg_sha256=G_.sha256(out / 'cfg_effective.json'))
    prob += [f'binding {k} stale' for k, x in checks.items() if b.get(k) != x]
    integ = s.get('integrity') or {}
    if integ.get('lock_sha256') != v['lock_sha256'] or integ.get('truth_manifest_sha256') != tm.get('manifest_sha256'):
        prob.append('score.json integrity block does not match the current lock / truth manifest')
    if b.get('scorer_sha256') != scorer_code_sha(code):
        prob.append('scorer/decision code changed since scoring')
    lk = json.loads((out / 'LOCK.json').read_text())
    if str((out / 'cfg_effective.json').resolve()) not in lk.get('config', {}):
        prob.append('the lock does not cover this cfg_effective.json')
    return not prob, prob


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*'); ap.add_argument('--candidate', help='LR,ITERS (one selection candidate as its own job)')
    ap.add_argument('--sizes', nargs='*', type=int)
    ap.add_argument('--lock-digest', help='truth stages: use this hex digest instead of sha256(LOCK.json); skips the preflight')
    ap.add_argument('--no-code-hash', action='store_true', help='lock verification skips the code-file hashes')
    a = ap.parse_args(argv); out = Path(a.out).resolve(); cfg, eff = effective_cfg(a.cfg, out)
    global CHECK_CODE
    CHECK_CODE = not a.no_code_hash
    if a.lock_digest:
        LOCK_DIGESTS[str(out)] = a.lock_digest
    st = ['contract', 'classical', 'select', 'kernels', 'lock', 'truth', 'score'] if a.stage == 'all' else [a.stage]
    for s in st:
        if s == 'contract': stage_contract(cfg, out)
        elif s == 'classical': stage_classical(cfg, out)
        elif s == 'select': stage_select(cfg, out, a.only, a.candidate.split(',') if a.candidate else None)
        elif s == 'kernels': stage_kernels(cfg, out, a.only, a.sizes)
        elif s == 'lock': stage_lock(cfg, out, eff)
        elif s == 'truth': stage_truth(cfg, out)
        elif s == 'truth_pass1': stage_truth_pass1(cfg, out, a.sizes)
        elif s == 'truth_decide': stage_truth_decide(cfg, out)
        elif s == 'truth_extend': stage_truth_extend(cfg, out, a.sizes)
        elif s == 'truth_finalize': stage_truth_finalize(cfg, out)
        elif s == 'score': stage_score(cfg, out)
        else: raise ValueError(s)


if __name__ == '__main__':
    main()
