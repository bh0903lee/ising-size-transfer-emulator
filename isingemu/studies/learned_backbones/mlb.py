"""Learned-backbone baselines (DilResKernel 'dilres', MPNNKernel 'mpnn') under the matched-comparison information
contract, evaluated on the matched-comparison task ('i5': equilibrium extrapolation + quench) and the temperature-protocol
task ('i9'). The numbers are decided in mlblib/{numerics,roll_adapter,ckstate,serial,resumable,models}.py, which are
hashed into the job identities; this file is CLI / identities / scoring and is not.
Legacy identifiers: i5 = matched comparison, i9 = driven protocols; h2h / h2hlib = head-to-head (matched-comparison)
code, proto = driven_protocols/proto.py.

Usage:  python mlb.py <stage> --cfg CFG --out OUT [--k K] [--method M] [--cand lr,iters,noise] [--part P]
                      [--protocol NAME] [--task i5|i9] [--check]
stages
  select     --k K --method M --cand lr,iters,noise   train ONE selection candidate (per-candidate job), identity-checked cache
  build      --k K --method M                         full selection (missing candidates + edge expansion) -> net + manifest
  i5roll     --k K --method M --part eq<L>|quench     resumable rollouts on the matched run's locked eval grid / quench times
  i9roll     --method M [--protocol NAME]             resumable protocol rollouts (one job per protocol; nets of k0)
  lock       --task i5 --k K | --task i9              provenance verification of every job identity, then h2hlib.lock
  score      --task i5 --k K | --task i9              joint re-score with the frozen scorers, bound to the current state
  decide [--check|--retire]                         fixed 4-test Holm family, re-verifies every score binding; --check =
                                                    read-only semantic check (decision == recomputed from current scores,
                                                    input SHAs bound); --retire = move a stale decision to decision_history/
  invalidate --task i5 --k K | --task i9              move stale outputs (changed parent) to invalidated/ (recorded)
  plan                                              print the job list (experiments/learned_backbones/run_study.py runs it)
  --check: exit 0 if the job's outputs exist and verify against the CURRENT identity, 3 otherwise (no computation).
  --no-code-hash: lock verification skips the code-file hashes (the released code is not the hashed code).

FROZEN CODE PATHS (imported read-only, never modified): h2hlib.kernels.{Staged, select_and_train, rollout_val_score,
train_kernel, chain_split}, h2hlib.rollout.{_Acc, kernel_init_eq, record_steps}, h2hlib.score.{score_eq, score_quench,
paired_ci}, h2hlib.lock, h2h.{integrity, effective_cfg}, proto.{schedule, errors, cycles_report, sizes_of, burn_of}.
Rollouts use mlblib.resumable, a checkpointing copy of the frozen eq_curve / quench_curve / run_protocol emulator branch
that is bitwise equal to them (tests/learned_backbones/test_resume.py). Training data, split, schedule, selection grid and rollout_val
budget are READ from the matched run's cfg_effective.json (method cfg['ref_method'], = emu_s1); only the noise axis is added.
INFORMATION: a baseline sees exactly what emu_s1 sees (contract coarse frames + temperatures, TC_NN, target lists).
External truth is opened ONLY by the score stage, after our lock exists and the external lock + truth manifest verify.
"""
import argparse
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

import mlblib  # noqa: F401  (sys.path: matched-comparison / driven-protocol / temperature-gradient folders)
import isingemu
from mlblib import numerics as NUM, ops, roll_adapter
from mlblib.models import C4R5_PARAMS

import h2h  # noqa: E402
from h2hlib import lock, score  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.kernels import _cand_name, chain_split  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

HERE = Path(__file__).resolve().parent
H2HLIB = isingemu.path('lib/h2hlib')
PROTO_PY = mlblib.PROTO / 'proto.py'
INH_PY = isingemu.path('studies/temperature_gradient/inh.py')
LIB = HERE / 'mlblib'
OUR_CODE = [Path(__file__).resolve()] + [LIB / f for f in ('__init__.py', 'models.py', 'ops.py', 'resumable.py', 'serial.py',
                                                                     'ckstate.py', 'numerics.py', 'roll_adapter.py')]
# Code whose bytes define the NUMBERS of a job (identity 'code'): a change rejects old candidates / nets /
# checkpoints / outputs of that kind. File-level split: numerical files
# (models, numerics = factory / runtime options / training adapter / state restore, serial = stored bytes, ckstate =
# checkpoint payload + RNG restore, resumable = engines, roll_adapter = identity -> engine arguments, __init__ = which
# frozen code is imported) are hashed; mlb.py (CLI, identities, queue, scoring) and ops.py (IO, sidecars,
# fencing) are NOT, so a log / CLI / IO edit does not invalidate finished GPU work. Scores and decisions bind mlb.py.
TRAIN_CODE = [LIB / f for f in ('__init__.py', 'models.py', 'numerics.py', 'serial.py')] + \
    [H2HLIB / 'kernels.py', H2HLIB / 'sim.py', H2HLIB / 'contract.py', H2HLIB / 'rollout.py']
ROLL_CODE = [LIB / f for f in ('__init__.py', 'models.py', 'numerics.py', 'serial.py', 'ckstate.py', 'resumable.py', 'roll_adapter.py')] + \
    [H2HLIB / 'kernels.py', H2HLIB / 'rollout.py', H2HLIB / 'sim.py', PROTO_PY]
SCORER_CODE = [Path(__file__).resolve(), H2HLIB / 'score.py', H2HLIB / 'stationarity.py', H2HLIB / 'stats.py', H2HLIB / 'lock.py',
               mlblib.H2H / 'h2h.py', PROTO_PY]
DECIDE_CODE = SCORER_CODE   # the decision rules live in mlb.py (stage_decide / compute_decision)
SCHEMA = dict(cand='mlb_cand_v2', build='mlb_build_v2', roll='mlb_roll_v3', score='mlb_score_v2', binding='mlb_binding_v1', decision='mlb_decision_v2')
FROZEN_TOL = 1e-9   # pre-declared tolerance of the frozen point reproduction gate (preregistration)
CHECK_CODE = True   # False with --no-code-hash
EXIT_NOT_DONE, EXIT_OOM = 3, 75


class ProvenanceError(RuntimeError):
    pass


class LockedError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ config

def rpath(p):
    """Config paths: absolute, or relative to the data root."""
    p = Path(p); return p if p.is_absolute() else isingemu.data_path(p).resolve()


def ext_path(p):
    """A path stored in an upstream run's cfg_effective.json: absolute (runs made with this code), '${DATA}/...', or a
    relative contract path of the original run layout ('.../s<k>/contract'), mapped to the data root."""
    p = str(p).replace('${DATA}', str(isingemu.data_root()))
    if Path(p).is_absolute():
        return Path(p)
    m = re.search(r'(?:^|/)s(\d+)/(contract.*)$', p)
    if m:
        return isingemu.data_path(f'matched_comparison/contract{m.group(1)}/{m.group(2)}').resolve()
    return isingemu.data_path(p).resolve()


def load_cfg(cfg_path, out):
    """Effective config (h2h.effective_cfg: persisted on first use, identical on every later call; refuses placeholders)."""
    out.mkdir(parents=True, exist_ok=True)
    return h2h.effective_cfg(cfg_path, out)


def methods(cfg):
    """Planned baseline units in CANONICAL order (family, seed) - independent of the order in the config."""
    ms = sorted(((f, int(j)) for f in cfg['families'] for j in cfg['model_seeds']))
    lock.check_method_names([f'{f}_s{j}' for f, j in ms])
    return {f'{f}_s{j}': dict(family=f, seed=j, arch=cfg['families'][f]) for f, j in ms}


def exec_cfg(cfg):
    """Execution options (do not change the function computed): fwd_chunk (forward split, models._Base.forward),
    ckpt_interval_s (rollout checkpoint period), device (declared device of production stages)."""
    return dict(dict(fwd_chunk=0, ckpt_interval_s=1200., device='cuda'), **(cfg.get('exec') or {}))


def fwd_chunk(cfg, family):
    return NUM.fwd_chunk(exec_cfg(cfg), family)


def backend(cfg, family):
    """Declared numerical backend (mlblib.numerics.backend): forward chunk, device, torch version, runtime flags."""
    return NUM.backend(exec_cfg(cfg), family)


env_ident = NUM.env_ident


def make_kernel(arch, cfg):
    """Convenience for callers with a cfg (the numerical factory itself is mlblib.numerics.make_kernel)."""
    return NUM.make_kernel(arch, fwd_chunk(cfg, arch['family']))


def check_device(cfg):
    want = exec_cfg(cfg)['device']
    if DEV.split(':')[0] != want:
        raise RuntimeError(f'production stage on device {DEV} but cfg exec.device = {want}')
    NUM.check_runtime()


def i5_dir(cfg, k):
    return rpath(cfg['i5_runs'][str(k)])


def ext_cfg(d):
    return json.loads((Path(d) / 'cfg_effective.json').read_text())


def emu_i5(ecfg, j):
    for n, mc in ecfg['methods'].items():
        if mc.get('type') == 'p2' and int(mc.get('seed', -1)) == int(j):
            return n
    return None


def emu_i9(j):
    return 'emu' if int(j) == 1 else f'emu_s{j}'


def train_settings(cfg, k):
    mc = ext_cfg(i5_dir(cfg, k))['methods'][cfg['ref_method']]
    sel = copy.deepcopy(mc['selection'])
    if cfg.get('selection_override'):
        sel.update(cfg['selection_override'])
    return dict(train_sizes=mc.get('train_sizes'), train_on_quench=mc.get('train_on_quench', False),
                quench_fraction=mc.get('quench_fraction', .25), selection=sel, ref_method=cfg['ref_method'],
                ref_selection_unmodified=not cfg.get('selection_override'))


sha_obj = ops.sha_obj


def _code_key(f):
    f = Path(f).resolve()
    try:
        return str(f.relative_to(mlblib.NEXT))   # machine-independent key for files of this package
    except ValueError:
        return str(f)


def code_sha(files):
    return ops.sha_obj({_code_key(f): lock.sha256(f) for f in files})


def contract_ident(d):
    """Contract identity = contract_id (sha of contract.json, which hashes every data file) + the exact file set."""
    d = Path(d); meta = json.loads((d / 'contract.json').read_text())
    have = sorted(p.name for p in d.iterdir() if p.is_file()); want = sorted(set(meta['files']) | {'contract.json'})
    if have != want:
        raise ProvenanceError(f'contract {d}: file set {have} differs from its manifest {want}')
    return dict(contract_id=contract_id(d), files=want)


def base_of(out, task, k=None):
    return out / (f's{k}' if task == 'i5' else 'i9')


def guard_production(cfg, out, task, k=None):
    """Lock-after rule: once a task is locked, production stages that could rewrite its inputs are refused;
    only verify -> score is allowed. Nets of contract i9_contract_seed are also inputs of the protocol lock."""
    locks = [base_of(out, task, k) / 'LOCK.json']
    if task == 'net':
        locks = [out / f's{k}' / 'LOCK.json'] + ([out / 'i9' / 'LOCK.json'] if int(k) == int(cfg.get('i9_contract_seed', 0)) else [])
    hit = [str(p) for p in locks if p.exists()]
    if hit:
        raise LockedError(f'refusing a production stage: locked outputs exist ({hit}); only verify -> score is allowed')


# ------------------------------------------------------------------------------------------------ training / selection

def noise_dir(pred, m, p):
    return pred / f'sel_{m}' / f'noise{p:g}'


def cand_identity(cfg, k, m, p, lr, it):
    mc = methods(cfg)[m]; ts = train_settings(cfg, k); sel = ts['selection']
    return dict(schema=SCHEMA['cand'], contract=contract_ident(i5_dir(cfg, k) / 'contract'), contract_seed=int(k), method=m,
                arch=dict(mc['arch'], noise=float(p)), seed=int(mc['seed']), lr=float(lr), iters=int(it),
                train=dict(train_sizes=ts['train_sizes'], train_on_quench=ts['train_on_quench'], quench_fraction=ts['quench_fraction']),
                split=dict(val_frac=sel.get('val_frac', .25), split_seed=sel.get('split_seed', 20261020)),
                eval_every=sel.get('eval_every'), criterion=sel.get('criterion'), rollout=sel.get('rollout'),
                code=code_sha(TRAIN_CODE), backend=backend(cfg, mc['family']))


def cand_files(nd, lr, it, sel):
    n = _cand_name(lr, it); r = sel.get('rollout') or {}
    fs = [nd / f'{n}.pt', nd / f'{n}.json']
    if r:
        fs.append(nd / (n + f".roll_{r['chains']}_{r['burn']}_{r['nrec']}.json"))
    return fs


def potential_candidates(sel):
    """Base grid + every candidate the frozen single edge expansion could add (lr x4 / 4, iters x2 from the winner).
    2000-iteration candidates are never reused as prefixes of 4000-iteration ones (cosine schedule depends on iters)."""
    lrs, its = list(sel['lr']), list(sel['iters']); c = {(float(a), int(b)) for a in lrs for b in its}
    if len(lrs) > 1:
        c |= {(max(lrs) * 4, int(b)) for b in its} | {(min(lrs) / 4, int(b)) for b in its}
    if len(its) > 1:
        c |= {(float(a), max(its) * 2) for a in lrs}
    return sorted(c)


def _readable(f):
    try:
        if f.suffix == '.pt':
            torch.load(f, map_location='cpu')
        else:
            json.loads(f.read_text())
        return True
    except Exception:   # noqa: BLE001
        return False


def prepare_cand(cfg, out, k, m, p, lr, it):
    """Identity check of one cached candidate BEFORE the frozen cache can reuse it. Files of another identity,
    files without a marker, changed/unreadable files are moved to invalidated/ (recorded). Leaves a 'pending' marker."""
    sel = train_settings(cfg, k)['selection']; nd = noise_dir(out / f's{k}' / 'pred', m, p); nd.mkdir(parents=True, exist_ok=True)
    ident = cand_identity(cfg, k, m, p, lr, it); mk = nd / f'{_cand_name(lr, it)}.identity.json'; fs = [f for f in cand_files(nd, lr, it, sel) if f.exists()]
    rec = None
    if mk.exists():
        try:
            rec = json.loads(mk.read_text())
        except Exception:   # noqa: BLE001
            rec = None
    why = None
    if fs and rec is None:
        why = 'cached candidate files without identity marker (unknown provenance)'
    elif rec is not None and rec.get('identity_sha') != sha_obj(ident):
        why = 'candidate identity changed (contract / split / arch / noise / train or selection config / code / backend)'
    elif rec is not None and any(f.name in rec.get('files', {}) and lock.sha256(f) != rec['files'][f.name] for f in fs):
        why = 'cached candidate file changed after it was recorded'
    elif any(not _readable(f) for f in fs):
        why = 'unreadable (partial) cached candidate file'
    if why:
        ops.invalidate(fs + [mk], why, out / f's{k}', dict(candidate=_cand_name(lr, it), method=m, noise=p)); rec = None
    files = (rec or {}).get('files', {})
    ops.write_identity_json(mk, dict(status='pending', files=files, updated_utc=ops.utc()), ident)
    return mk, ident


def run_env():
    """Provenance of the process that produced an output: actual environment (torch, CUDA,
    cuDNN, GPU name, actual runtime flags) and the declared flags. Recorded in sidecars / markers / manifests, NOT in
    the identity (CPU --check processes must recompute identities)."""
    return dict(env=NUM.env_ident(), runtime_declared=dict(NUM.RUNTIME))


def finalize_cand(cfg, out, k, m, p, lr, it, ident):
    sel = train_settings(cfg, k)['selection']; nd = noise_dir(out / f's{k}' / 'pred', m, p); mk = nd / f'{_cand_name(lr, it)}.identity.json'
    files = {f.name: lock.sha256(f) for f in cand_files(nd, lr, it, sel) if f.exists()}
    try:
        old = json.loads(mk.read_text())
    except Exception:   # noqa: BLE001
        old = {}
    # the environment of the process that TRAINED the candidate: kept if the files are unchanged since it was recorded
    trained = old.get('trained') if old.get('status') == 'done' and old.get('files') == files and old.get('trained') else run_env()
    ops.write_identity_json(mk, dict(status='done', files=files, updated_utc=ops.utc(), trained=trained), ident)


def cand_problems(cfg, out, k, m, p, lr, it):
    sel = train_settings(cfg, k)['selection']; nd = noise_dir(out / f's{k}' / 'pred', m, p)
    ok, why = ops.verify_identity_json(nd / f'{_cand_name(lr, it)}.identity.json', cand_identity(cfg, k, m, p, lr, it))
    if not ok:
        return [f'candidate {m} {p:g} {lr:g},{it}: marker {why}']
    rec = json.loads((nd / f'{_cand_name(lr, it)}.identity.json').read_text()); out_ = []
    if rec['status'] != 'done':
        out_.append('candidate not finalised')
    for f in cand_files(nd, lr, it, sel)[:2]:
        if not f.exists() or rec['files'].get(f.name) != lock.sha256(f):
            out_.append(f'candidate file {f.name} missing or changed')
    return out_


def stage_select(cfg, out, k, m, cand, check=False):
    lr, it, p = cand.split(','); lr, it, p = float(lr), int(it), float(p)
    if p not in cfg['noise_grid']:
        raise ValueError(f'noise {p} not in the prespecified grid {cfg["noise_grid"]}')
    if check:
        return not cand_problems(cfg, out, k, m, p, lr, it)
    guard_production(cfg, out, 'net', k); check_device(cfg)
    if not cand_problems(cfg, out, k, m, p, lr, it):
        print('candidate already done', m, cand, flush=True); return True
    mc = methods(cfg)[m]; ts = train_settings(cfg, k); C = Contract(i5_dir(cfg, k) / 'contract')
    _, ident = prepare_cand(cfg, out, k, m, p, lr, it)
    data = NUM.training_data(C, ts); ops.fence('candidate training')
    _, rec = NUM.train_select(mc['arch'], ident['arch']['noise'], ident['backend']['fwd_chunk'], data, ts, ident['seed'],
                              noise_dir(out / f's{k}' / 'pred', m, p), only=(ident['lr'], ident['iters']))
    finalize_cand(cfg, out, k, m, p, lr, it, ident)
    print('candidate', m, lr, it, p, 'val_nll', rec['val_nll'], 'train_s', round(rec.get('train_s', 0), 1), flush=True)
    return True


def build_identity(cfg, k, m):
    mc = methods(cfg)[m]; ts = train_settings(cfg, k)
    return dict(schema=SCHEMA['build'], contract=contract_ident(i5_dir(cfg, k) / 'contract'), contract_seed=int(k), method=m,
                arch=mc['arch'], seed=int(mc['seed']), train_settings=ts, noise_grid=[float(x) for x in cfg['noise_grid']],
                rule='per noise: frozen select_and_train (rollout_val, one edge expansion); overall min rollout_val, ties -> smaller noise',
                code=code_sha(TRAIN_CODE), backend=backend(cfg, mc['family']))


def net_problems(cfg, out, k, m):
    """Current validity of the selected net: hash, build identity (inputs), and every parent candidate file unchanged."""
    pred = out / f's{k}' / 'pred'; net = pred / f'net_{m}.pt'; mp = pred / f'net_{m}.manifest.json'
    if not net.exists() or not mp.exists():
        return [f'{m}: net or manifest missing']
    man = json.loads(mp.read_text()); bad = []
    if man.get('schema') != 'mlb_net_manifest_v2':
        return [f'{m}: manifest schema {man.get("schema")}']
    if lock.sha256(net) != man['net_sha256']:
        bad.append(f'{m}: net hash differs from manifest')
    try:
        bi = build_identity(cfg, k, m)
    except ProvenanceError as e:
        return [str(e)]
    if man.get('build_identity_sha') != sha_obj(bi):
        bad.append(f'{m}: build identity changed (contract / split / arch / settings / code / backend)')
    for rel, h in man.get('parents', {}).items():
        f = pred / rel
        if not f.exists() or lock.sha256(f) != h:
            bad.append(f'{m}: parent candidate file {rel} missing or changed (candidate re-trained after build)')
    sj = pred / f'{m}_selection.json'
    if not sj.exists() or lock.sha256(sj) != man.get('selection_sha256'):
        bad.append(f'{m}: selection record missing or changed')
    # the saved net must hold EXACTLY the weights of the selected candidate (tensor digest)
    ch = man.get('chosen') or {}
    rel = chosen_cand_rel(m, ch.get('noise'), ch.get('name')) if ch.get('name') is not None and ch.get('noise') is not None else None
    if rel is None or man.get('chosen_candidate') != rel:
        bad.append(f'{m}: manifest does not name the chosen candidate file')
    elif not (pred / rel).exists():
        bad.append(f'{m}: chosen candidate file {rel} missing')
    else:
        try:
            dn, dc = state_digest(net), state_digest(pred / rel)
        except Exception as e:   # noqa: BLE001
            dn, dc = None, f'unreadable: {e}'
        if dn is None or dn != dc or dn != man.get('state_digest'):
            bad.append(f'{m}: net weights differ from the selected candidate {rel} (or from the recorded digest)')
    return bad


def chosen_cand_rel(m, noise, name):
    return str(noise_dir(Path('.'), m, float(noise)) / f'{name}.pt')


def state_digest(path):
    """sha256 over the sorted (name, dtype, shape, bytes) of a saved state_dict (format-independent weight identity)."""
    import hashlib
    sd = torch.load(path, map_location='cpu'); h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def net_ref(out, k, m):
    man = json.loads((out / f's{k}' / 'pred' / f'net_{m}.manifest.json').read_text())
    return dict(net_sha256=man['net_sha256'], build_identity_sha=man['build_identity_sha'])


def stage_build(cfg, out, k, m, check=False):
    """Selection over the noise axis: for each prespecified noise level the frozen select_and_train (lr x iters grid,
    rollout_val criterion, one edge expansion) picks a winner; the overall choice is the minimum rollout_val score over
    the noise levels, exact ties -> smaller noise. Saves net_<m>.pt + manifest (with identity and parent hashes)."""
    if check:
        return not net_problems(cfg, out, k, m)
    guard_production(cfg, out, 'net', k); check_device(cfg)
    pred = out / f's{k}' / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    if (pred / f'net_{m}.manifest.json').exists() or (pred / f'net_{m}.pt').exists():
        bad = net_problems(cfg, out, k, m)
        if not bad:
            print('net already built and valid', m, flush=True); return True
        ops.invalidate([pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json'], 'net rejected: ' + '; '.join(bad),
                       out / f's{k}', dict(method=m))
    mc = methods(cfg)[m]; ts = train_settings(cfg, k); C = Contract(i5_dir(cfg, k) / 'contract')
    if ts['selection'].get('criterion') != 'rollout_val':
        raise RuntimeError('the reference selection criterion must be rollout_val')
    data = NUM.training_data(C, ts); per = {}; models_ = {}; t0 = time.time(); idents = {}; bi = build_identity(cfg, k, m)
    _, _, split_man = chain_split(data, ts['selection'].get('val_frac', .25), ts['selection'].get('split_seed', 20261020))
    for p in cfg['noise_grid']:
        for lr, it in potential_candidates(ts['selection']):
            idents[(p, lr, it)] = prepare_cand(cfg, out, k, m, p, lr, it)[1]
        ops.fence('selection training')
        kmod, rec = NUM.train_select(bi['arch'], p, bi['backend']['fwd_chunk'], data, ts, bi['seed'], noise_dir(pred, m, p))
        for (pp, lr, it), ident in idents.items():
            if pp == p:
                finalize_cand(cfg, out, k, m, p, lr, it, ident)
        sc = rec['rollout_val'][rec['chosen']['name']]['score']
        if not np.isfinite(sc):
            sc = float('inf')
        rec.pop('split', None); per[f'{p:g}'] = dict(record=rec, score=sc, noise=p); models_[p] = kmod
    best = NUM.choose_noise(per)
    if not np.isfinite(best['score']):
        raise RuntimeError(f'{m}: no finite rollout_val score for any noise level (stop rule S3: family failed to train)')
    kmod = models_[best['noise']]; ch = best['record']['chosen']; net = pred / f'net_{m}.pt'
    ops.atomic_write_bytes(net, NUM.net_bytes(kmod))
    sel = dict(method=m, rule='per noise level: frozen select_and_train (rollout_val, one edge expansion); overall: min rollout_val score, ties -> smaller noise',
               chosen=dict(ch, noise=best['noise']),
               per_noise={kk: dict(score=v['score'], chosen=v['record']['chosen'], initial_winner=v['record']['initial_winner'],
                                   edge_flags_initial=v['record']['edge_flags_initial'], expansion=v['record']['expansion'],
                                   edge_flags_final=v['record']['edge_flags_final'],
                                   candidates=[{x: c[x] for x in ('name', 'lr', 'iters', 'val_nll', 'train_s') if x in c} for c in v['record']['candidates']],
                                   rollout_val=v['record']['rollout_val']) for kk, v in per.items()},
               build_s=time.time() - t0)
    ops.atomic_write_bytes(pred / f'{m}_selection.json', json.dumps(sel, indent=1, default=score._f).encode())
    parents = {}
    for p in cfg['noise_grid']:
        nd = noise_dir(pred, m, p)
        for f in sorted(nd.glob('cand_*')):
            if not f.name.endswith('.identity.json'):
                parents[str(f.relative_to(pred))] = lock.sha256(f)
    man = dict(schema='mlb_net_manifest_v2', method=m, family=mc['family'], arch=dict(mc['arch'], noise=best['noise']), n_params=kmod.n_params,
               n_params_rel_c4r5=kmod.n_params / C4R5_PARAMS, seed=mc['seed'], contract_id=contract_id(C.dir),
               contract_J2=float(C.cfg['J2']), contract_sizes=list(C.sizes), contract_seed=int(C.cfg.get('seed', 0)),
               train_settings=ts, chosen=dict(ch, noise=best['noise']), net_sha256=lock.sha256(net),
               models_sha256=lock.sha256(HERE / 'mlblib' / 'models.py'), split_manifest_sha=sha_obj(split_man), backend=backend(cfg, mc['family']),
               info_tier='A (contract coarse frames' + (' + contract quench frames)' if ts['train_on_quench'] else ')'),
               build_identity_sha=sha_obj(bi), build_identity=bi, parents=parents, selection_sha256=lock.sha256(pred / f'{m}_selection.json'),
               chosen_candidate=chosen_cand_rel(m, best['noise'], ch['name']), state_digest=state_digest(net), **run_env())
    ops.atomic_write_json(pred / f'net_{m}.manifest.json', man)
    print('built', m, 'contract', k, json.dumps(man['chosen']), flush=True)
    return True


def load_net(pred, m, C, arch_cfg=None, cfg=None, chunk=None):
    """Rebuild a baseline from net_<m>.pt and VERIFY its manifest against contract C (hash, contract id, J2, sizes, arch)."""
    net = Path(pred) / f'net_{m}.pt'; man = json.loads((Path(pred) / f'net_{m}.manifest.json').read_text()); bad = []
    if man['net_sha256'] != lock.sha256(net):
        bad.append('net hash differs from manifest')
    if man['contract_id'] != contract_id(C.dir):
        bad.append('trained on another contract')
    if float(man['contract_J2']) != float(C.cfg['J2']) or not set(man['train_settings']['train_sizes'] or []) <= set(C.sizes):
        bad.append('J2 / train sizes inconsistent with the contract')
    if arch_cfg is not None and {k: v for k, v in man['arch'].items() if k != 'noise'} != {k: v for k, v in arch_cfg.items()}:
        bad.append('architecture differs from config')
    if bad:
        raise ProvenanceError(f'{net}: ' + '; '.join(bad))
    if chunk is None:
        chunk = fwd_chunk(cfg, man['arch']['family']) if cfg is not None else 0
    return NUM.load_state(man['arch'], chunk, net), man


# ------------------------------------------------------------------------------------------------ job identities

def i5_targets(cfg, k):
    tg = copy.deepcopy(ext_cfg(i5_dir(cfg, k))['targets'])
    for kk, v in (cfg.get('i5_targets_override') or {}).items():
        tg[kk] = v
    return tg


def i5_grid(cfg, k):
    egp = i5_dir(cfg, k) / 'pred' / 'eval_grid.json'
    return {int(L): v for L, v in json.loads(egp.read_text())['grid'].items()}, lock.sha256(egp)


def i5_identity(cfg, out, k, m, part, L):
    """Identity of one matched-comparison rollout output: contract, selected net (sha + build identity), eval grid, rollout
    configuration, RNG label, numerics code and backend."""
    tg = i5_targets(cfg, k)
    d = dict(schema=SCHEMA['roll'], task='i5', contract_seed=int(k), method=m, part=part, L=int(L), net=net_ref(out, k, m),
             contract=contract_ident(i5_dir(cfg, k) / 'contract'), code=code_sha(ROLL_CODE), backend=backend(cfg, methods(cfg)[m]['family']),
             targets_override=bool(cfg.get('i5_targets_override')))
    if part.startswith('eq'):
        G, gsha = i5_grid(cfg, k)
        d.update(eval_grid_sha256=gsha, Ts=[float(x) for x in G[int(L)]], chains=int(tg['chains']), burn=int(tg['burn'][str(L)]),
                 nrec=int(tg['nrec'][str(L)]), rng=['roll', m, int(L)])
    else:
        q = tg['quench']; d.update(Tq=float(q['Tq']), chains=int(q['chains']), t=[int(x) for x in q['t']], rng=['quench', m, int(L)])
    return d


def i9_setup(cfg):
    import proto
    ext = rpath(cfg['i9_run']); ic = ext_cfg(ext); ev = dict(ic['eval'], **(cfg.get('i9_eval_override') or {}))
    prots = [p for p in ic['protocols'] if not cfg.get('i9_protocols') or p['name'] in cfg['i9_protocols']]
    return proto, ext, ic, ev, prots


def i9_identity(cfg, out, m, p, L):
    proto, ext, ic, ev, prots = i9_setup(cfg); k0 = cfg['i9_contract_seed']
    return dict(schema=SCHEMA['roll'], task='i9', method=m, protocol=p, L=int(L), chains=int(ev['chains']), burn=int(proto.burn_of(p, ev)),
                rng=['protocol', m, p['name'], int(L)], net=net_ref(out, k0, m), contract_seed=int(k0),
                contract=contract_ident(ext_path(ic['contract'])), eval_override=bool(cfg.get('i9_eval_override')),
                code=code_sha(ROLL_CODE), backend=backend(cfg, methods(cfg)[m]['family']))


def i5_parts(cfg, k):
    tg = i5_targets(cfg, k)
    return [f'eq{L}' for L in tg['sizes']] + (['quench'] if 'quench' in tg else [])


def i5_outputs(cfg, out, k, m, part):
    """[(rel final, identity)] and (rel info, info identity) of one matched-comparison job (identities computed from CURRENT parents)."""
    tg = i5_targets(cfg, k)
    if part.startswith('eq'):
        L = int(part[2:])
        if L not in tg['sizes']:
            raise ValueError(f'L{L} not a matched-comparison target size')
        fin = [(f'pred/{m}_eq_L{L}.npz', i5_identity(cfg, out, k, m, part, L))]
    elif part == 'quench':
        fin = [(f'pred/{m}_quench_L{L}.npz', i5_identity(cfg, out, k, m, part, L)) for L in tg['quench']['sizes']]
    else:
        raise ValueError(part)
    return fin, (f'pred/{m}_info_{part}.json', dict(job='i5', part=part, finals={r: sha_obj(i) for r, i in fin}))


def i9_outputs(cfg, out, m, p):
    proto, ext, ic, ev, prots = i9_setup(cfg)
    fin = [(f"pred/{m}_{p['name']}_L{L}.npz", i9_identity(cfg, out, m, p, L)) for L in proto.sizes_of(p, ev)]
    return fin, (f"pred/{m}_i9info_{p['name']}.json", dict(job='i9', protocol=p['name'], finals={r: sha_obj(i) for r, i in fin}))


def outputs_problems(base, fin, info):
    bad = []
    for rel, ident in fin:
        ok, why = ops.verify_final(base / rel, ident)
        if not ok:
            bad.append(f'{rel}: {why}')
    ok, why = ops.verify_identity_json(base / info[0], info[1])
    if not ok:
        bad.append(f'{info[0]}: {why}')
    return bad


def produce(cfg, base, rel, ident, compute):
    """Return the committed final (sidecar) of rel, computing / resuming it if needed. compute(ck) -> (arrays, stats)."""
    p = base / rel; ok, why = ops.verify_final(p, ident)
    if ok:
        return json.loads(ops.sidecar_path(p).read_text()), 'done'
    if p.exists() or ops.sidecar_path(p).exists():
        ops.invalidate([p, ops.sidecar_path(p)], f'final output rejected: {why}', base, dict(identity_sha=sha_obj(ident)))
    ck = ops.Checkpoint(base / 'work' / (Path(rel).stem + '.ckpt.pt'), dict(job=ident, env=NUM.env_ident()), base, exec_cfg(cfg)['ckpt_interval_s'])
    ops.fault('oom_roll')   # test hook: simulated allocator OOM before the rollout
    arrays, stats = compute(ck)
    sc = ops.write_final_npz(p, arrays, ident, extra=dict(run=stats, ckpt=ck.stats(), **run_env()))
    ok, why = ops.verify_final(p, ident)
    if not ok:
        raise RuntimeError(f'{rel}: committed output does not verify: {why}')
    ck.remove()
    return sc, 'computed'


def _interval(cfg):
    return exec_cfg(cfg)['ckpt_interval_s']


# ------------------------------------------------------------------------------------------------ rollouts

def stage_i5roll(cfg, out, k, m, part, check=False):
    base = out / f's{k}'
    if check:
        try:
            fin, info = i5_outputs(cfg, out, k, m, part)
        except (FileNotFoundError, KeyError, ProvenanceError):
            return False
        return not outputs_problems(base, fin, info) and not net_problems(cfg, out, k, m)
    guard_production(cfg, out, 'i5', k); check_device(cfg)
    bad = net_problems(cfg, out, k, m)
    if bad:
        raise ProvenanceError('; '.join(bad))
    ext = i5_dir(cfg, k); C = Contract(ext / 'contract'); tg = i5_targets(cfg, k)
    fin, info = i5_outputs(cfg, out, k, m, part); G, gsha = i5_grid(cfg, k); sc = {}
    kern, man = load_net(base / 'pred', m, C, methods(cfg)[m]['arch'], cfg, chunk=fin[0][1]['backend']['fwd_chunk'])
    adapter = roll_adapter.i5_eq if part.startswith('eq') else roll_adapter.i5_quench
    for rel, ident in fin:
        sc[rel], how = produce(cfg, base, rel, ident, lambda ck, ident=ident: adapter(kern, ident, ck))
        print('i5roll', m, k, part, rel, how, round(sc[rel]['run']['elapsed_s'], 1), flush=True)
    rec = dict(method=m, part=part, eval_grid_sha256=gsha, targets_sha=sha_obj(tg), targets_override=bool(cfg.get('i5_targets_override')),
               manifest=man, roll_s=sum(s['run']['elapsed_s'] for s in sc.values()),
               ckpt_io_s=sum(s['ckpt']['ckpt_io_s'] for s in sc.values()), finals_sidecar_sha={r: ops.sha_obj(s) for r, s in sc.items()})
    ops.write_identity_json(base / info[0], rec, info[1])
    return True


def stage_i9roll(cfg, out, m, protocol=None, check=False):
    proto, ext, ic, ev, prots = i9_setup(cfg); k0 = cfg['i9_contract_seed']; base = out / 'i9'
    if protocol is not None:
        prots = [p for p in prots if p['name'] == protocol]
        if not prots:
            raise ValueError(f'unknown protocol {protocol}')
    if check:
        try:
            return all(not outputs_problems(base, *i9_outputs(cfg, out, m, p)) for p in prots) and not net_problems(cfg, out, k0, m)
        except (FileNotFoundError, KeyError, ProvenanceError):
            return False
    guard_production(cfg, out, 'i9'); check_device(cfg)
    C = Contract(ext_path(ic['contract']))
    if contract_id(C.dir) != contract_id(i5_dir(cfg, k0) / 'contract'):
        raise ProvenanceError('protocol-run contract is not the matched-comparison contract of i9_contract_seed')
    bad = net_problems(cfg, out, k0, m)
    if bad:
        raise ProvenanceError('; '.join(bad))
    kern, man = load_net(out / f's{k0}' / 'pred', m, C, methods(cfg)[m]['arch'], cfg, chunk=backend(cfg, methods(cfg)[m]['family'])['fwd_chunk'])
    (base / 'pred').mkdir(parents=True, exist_ok=True)
    for p in prots:
        fin, info = i9_outputs(cfg, out, m, p); sc = {}
        for rel, ident in fin:
            sc[rel], how = produce(cfg, base, rel, ident, lambda ck, ident=ident: roll_adapter.i9_protocol(proto, kern, ident, ck))
            print('i9roll', m, p['name'], ident['L'], how, round(sc[rel]['run']['elapsed_s'], 1), flush=True)
        rec = dict(method=m, protocol=p['name'], manifest=man, eval=ev, eval_override=bool(cfg.get('i9_eval_override')),
                   roll_s=sum(s['run']['elapsed_s'] for s in sc.values()), ckpt_io_s=sum(s['ckpt']['ckpt_io_s'] for s in sc.values()),
                   finals_sidecar_sha={r: ops.sha_obj(s) for r, s in sc.items()})
        ops.write_identity_json(base / info[0], rec, info[1])
    return True


# ------------------------------------------------------------------------------------------------ provenance + lock

def expected(cfg, task, k=None):
    ms = methods(cfg); r = ['pred/external_state.json']
    if task == 'i5':
        tg = i5_targets(cfg, k)
        for m in ms:
            r += [f'pred/net_{m}.pt', f'pred/net_{m}.manifest.json', f'pred/{m}_selection.json']
            r += [f'pred/{m}_eq_L{L}.npz' for L in tg['sizes']] + [f'pred/{m}_info_eq{L}.json' for L in tg['sizes']]
            if 'quench' in tg:
                r += [f'pred/{m}_quench_L{L}.npz' for L in tg['quench']['sizes']] + [f'pred/{m}_info_quench.json']
    else:
        proto, ext, ic, ev, prots = i9_setup(cfg)
        for m in ms:
            r += [f"pred/{m}_i9info_{p['name']}.json" for p in prots]
            r += [f"pred/{m}_{p['name']}_L{L}.npz" for p in prots for L in proto.sizes_of(p, ev)]
    return r


def provenance_problems(cfg, out, task, k=None):
    """Every job identity of the task re-derived from the CURRENT parents and compared with the committed outputs
    candidate -> selected net -> rollout chain. Empty list = consistent."""
    bad = []; ms = methods(cfg)
    if task == 'i5':
        base = out / f's{k}'
        for m in ms:
            nb = net_problems(cfg, out, k, m); bad += nb
            if nb:
                continue
            for part in i5_parts(cfg, k):
                bad += [f'{m} {part}: {x}' for x in outputs_problems(base, *i5_outputs(cfg, out, k, m, part))]
    else:
        base = out / 'i9'; k0 = cfg['i9_contract_seed']; proto, ext, ic, ev, prots = i9_setup(cfg)
        for m in ms:
            nb = net_problems(cfg, out, k0, m); bad += nb
            if nb:
                continue
            for p in prots:
                bad += [f"{m} {p['name']}: {x}" for x in outputs_problems(base, *i9_outputs(cfg, out, m, p))]
    return bad


def stage_invalidate(cfg, out, task, k=None):
    """Move outputs whose identity no longer matches the current parents to invalidated/ (recorded; nothing deleted).
    Only descendants of a changed parent are affected. Refused once the task is locked."""
    guard_production(cfg, out, task, k); moved = []
    base = base_of(out, task, k); ms = methods(cfg)
    kk = k if task == 'i5' else cfg['i9_contract_seed']
    for m in ms:
        nb = net_problems(cfg, out, kk, m)
        if nb and task == 'i5' and ((out / f's{kk}' / 'pred' / f'net_{m}.pt').exists() or (out / f's{kk}' / 'pred' / f'net_{m}.manifest.json').exists()):
            pr = out / f's{kk}' / 'pred'
            moved.append(ops.invalidate([pr / f'net_{m}.pt', pr / f'net_{m}.manifest.json', pr / f'{m}_selection.json'], 'net: ' + '; '.join(nb), out / f's{kk}', dict(method=m)))
        jobs = [i5_outputs_safe(cfg, out, k, m, part) for part in i5_parts(cfg, k)] if task == 'i5' else \
            [i9_outputs_safe(cfg, out, m, p) for p in i9_setup(cfg)[4]]
        for fin, info, rels in jobs:
            stale, pending = [], []
            for rel in rels:
                f = base / rel
                if not f.exists() and not ops.sidecar_path(f).exists():
                    continue
                if fin is None:   # parent net absent (e.g. just invalidated): decided after the rebuild, never guessed
                    pending.append(rel); continue
                ok, why = ops.verify_final(f, fin[rel]) if rel.endswith('.npz') else ops.verify_identity_json(f, info)
                if not ok:
                    stale += [f, ops.sidecar_path(f)]
            if stale:
                moved.append(ops.invalidate(stale, 'descendant of a changed parent (identity differs)', base, dict(method=m)))
            if pending:
                print('parent missing, left for re-check after the rebuild:', pending, flush=True)
    print('invalidated', sum(len(r['moved']) for r in moved), 'files', flush=True)
    return moved


def i5_outputs_safe(cfg, out, k, m, part):
    tg = i5_targets(cfg, k)
    Ls = [int(part[2:])] if part.startswith('eq') else tg['quench']['sizes']
    rels = [f'pred/{m}_eq_L{L}.npz' if part.startswith('eq') else f'pred/{m}_quench_L{L}.npz' for L in Ls] + [f'pred/{m}_info_{part}.json']
    try:
        fin, info = i5_outputs(cfg, out, k, m, part); return dict(fin), info[1], rels
    except (FileNotFoundError, KeyError):
        return None, None, rels


def i9_outputs_safe(cfg, out, m, p):
    proto, ext, ic, ev, prots = i9_setup(cfg)
    rels = [f"pred/{m}_{p['name']}_L{L}.npz" for L in proto.sizes_of(p, ev)] + [f"pred/{m}_i9info_{p['name']}.json"]
    try:
        fin, info = i9_outputs(cfg, out, m, p); return dict(fin), info[1], rels
    except (FileNotFoundError, KeyError):
        return None, None, rels


def external_state(ext):
    ext = Path(ext); tm = ext / 'truth' / 'TRUTH_MANIFEST.json'; lk = ext / 'LOCK.json'
    return dict(external_run=str(ext), external_lock_sha256=lock.sha256(lk) if lk.exists() else None,
                external_truth_files=len(list((ext / 'truth').glob('*'))) if (ext / 'truth').exists() else 0,
                external_truth_manifest=json.loads(tm.read_text()).get('completed_utc') if tm.exists() else None,
                external_score_exists=(ext / 'score.json').exists(),
                lock_relation='post_truth' if (ext / 'truth').exists() and any((ext / 'truth').iterdir()) else 'pre_truth',
                recorded_utc=ops.utc())


def lock_paths(cfg, out, task, k=None):
    if task == 'i5':
        return out / f's{k}', i5_dir(cfg, k), i5_dir(cfg, k) / 'contract'
    return out / 'i9', rpath(cfg['i9_run']), i5_dir(cfg, cfg['i9_contract_seed']) / 'contract'


def stage_lock(cfg, out, cfg_path, task, k=None, check=False):
    base, ext, contract_dir = lock_paths(cfg, out, task, k)
    if (base / 'LOCK.json').exists():   # idempotent for the runner: an existing lock must verify; it is never re-created
        ours = our_integrity(base)
        if check:
            return ours['ok']
        if not ours['ok']:
            raise RuntimeError(f'existing lock does not verify: {ours["problems"]}')
        print('already locked', task, k, ours['lock_sha256'], flush=True); return True
    if check:
        return False
    bad = provenance_problems(cfg, out, task, k)
    if bad:
        raise ProvenanceError(f'refusing to lock {task} {k}: {len(bad)} provenance problems, e.g. {bad[:6]}')
    (base / 'pred').mkdir(parents=True, exist_ok=True)
    ops.atomic_write_json(base / 'pred' / 'external_state.json', external_state(ext))
    code = [str(p) for p in OUR_CODE] + h2h.shared_code() + [str(PROTO_PY), str(INH_PY), str(contract_dir / 'contract.json')]
    if task == 'i9':   # the nets used for the protocols live in the s<k0> folder: lock them (and their records) as code
        p0 = out / f"s{cfg['i9_contract_seed']}" / 'pred'
        for m in methods(cfg):
            code += [str(p0 / f'net_{m}.pt'), str(p0 / f'net_{m}.manifest.json'), str(p0 / f'{m}_selection.json')]
    ops.fence('lock')
    d, rec = lock.create(base / 'LOCK.json', base, ['pred/**'], sorted(set(code)), cfg_path, ['truth/**'],
                         note=f"ML baselines {task} (learned backbones; {cfg.get('lock_note', '')})",
                         task_ledger=None, artifact_dirs=[contract_dir], required=expected(cfg, task, k))
    print('LOCKED', task, k, rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)
    ops.fault('after_lock')
    return True


def our_integrity(base):
    """Our lock has no truth of its own: ok = every non-truth verify item clean (lock.PREFLIGHT_KEYS)."""
    v = lock.verify(base / 'LOCK.json', base, CHECK_CODE); bad = {kk: v[kk] for kk in lock.PREFLIGHT_KEYS if v[kk]}
    return dict(ok=not bad, problems=bad, lock_sha256=v['lock_sha256'], created_utc=v['created_utc'])


def require(ok, what, cfg, notes):
    if ok:
        return
    if cfg.get('smoke_allow_external_integrity_failure') and what.startswith('external'):
        notes.append(f'SMOKE: {what} failed and was ignored (smoke_allow_external_integrity_failure)'); return
    raise RuntimeError(f'integrity check failed: {what}')


# ------------------------------------------------------------------------------------------------ score binding

def binding_now(cfg, out, task, k=None):
    """The state a score depends on, recomputed from the files NOW: our lock (verify + digest), the external lock and
    truth manifest (verify + digests), the external frozen score file, the scorer code and the effective config."""
    base, ext, _ = lock_paths(cfg, out, task, k)
    ours = our_integrity(base) if (base / 'LOCK.json').exists() else dict(ok=False, lock_sha256=None, problems='no lock')
    if (ext / 'LOCK.json').exists():
        v = lock.verify(ext / 'LOCK.json', ext, CHECK_CODE); tm = lock.verify_truth_manifest(ext, v['lock_sha256'])
    else:
        v, tm = dict(ok=False, lock_sha256=None), dict(ok=False)
    return dict(schema=SCHEMA['binding'], task=task, contract_seed=k, our_lock_sha=ours['lock_sha256'], our_lock_ok=bool(ours['ok']),
                ext_lock_sha=v['lock_sha256'], ext_lock_ok=bool(v['ok']), ext_truth_manifest_sha=tm.get('manifest_sha256'),
                ext_truth_ok=bool(tm['ok']), ext_score_sha=lock.sha256(ext / 'score.json') if (ext / 'score.json').exists() else None,
                scorer_sha=code_sha(SCORER_CODE), cfg_sha=lock.sha256(out / 'cfg_effective.json'), units=list(methods(cfg)),
                smoke_external_allowed=bool(cfg.get('smoke_allow_external_integrity_failure')))


def binding_problems(cfg, out, task, k, sc):
    """Problems of a score file against the current state; [] = the score may count."""
    bad = []
    if sc.get('schema') != SCHEMA['score']:
        return [f'score schema {sc.get("schema")!r} (stale or foreign score file)']
    if sc.get('task') != task or (task == 'i5' and sc.get('contract_seed') != k):
        bad.append('score task / contract differs')
    b0 = sc.get('binding') or {}; b1 = binding_now(cfg, out, task, k)
    for key in b1:
        if b0.get(key) != b1[key]:
            bad.append(f'binding {key}: recorded {str(b0.get(key))[:24]} != now {str(b1[key])[:24]}')
    if not b1['our_lock_ok']:
        bad.append('our lock does not verify now')
    if not (b1['ext_lock_ok'] and b1['ext_truth_ok']) and not b1['smoke_external_allowed']:
        bad.append('external lock / truth manifest does not verify now')
    g = sc.get('frozen_point_reproduction') or {}
    if not g.get('passed'):
        bad.append(f'frozen point reproduction gate not passed ({g.get("reason", "missing")})')
    return bad


def frozen_gate(diffs, extra_ok=True, reason=None):
    mx = max(diffs) if diffs else None
    passed = bool(diffs) and mx <= FROZEN_TOL and extra_ok
    return dict(n=len(diffs), max_abs_diff=mx, tol=FROZEN_TOL, passed=passed,
                reason=reason or ('ok' if passed else ('no frozen values compared' if not diffs else f'max diff {mx} > tol {FROZEN_TOL}')))


# ------------------------------------------------------------------------------------------------ scoring

def stage_score_i5(cfg, out, k, check=False):
    base = out / f's{k}'
    if check:
        p = base / 'score_i5.json'
        return p.exists() and not binding_problems(cfg, out, 'i5', k, json.loads(p.read_text()))
    ops.fault('before_score')
    ext = i5_dir(cfg, k); ecfg = ext_cfg(ext); notes = []
    ours = our_integrity(base); require(ours['ok'], f'our lock {ours["problems"]}', cfg, notes)
    v_ext, tm_ext = h2h.integrity(ext, CHECK_CODE)
    require(v_ext['ok'] and tm_ext['ok'], f'external matched-comparison run {ext} lock/truth manifest', cfg, notes)
    elock = json.loads((ext / 'LOCK.json').read_text()); Pe = lock.Locked(ext / 'LOCK.json', ext); Po = lock.Locked(base / 'LOCK.json', base)
    tg = ecfg['targets']; ms = methods(cfg); Ls = tg['sizes']
    for m in ms:
        for L in Ls:
            inf = Po.json(f'pred/{m}_info_eq{L}.json')
            require(inf['eval_grid_sha256'] == elock['predictions'].get('pred/eval_grid.json'), f'external: eval grid of {m} L{L} not the locked matched-comparison grid', cfg, notes)
            require(not inf['targets_override'], f'external: {m} rolled out with a smoke target override', cfg, notes)
    ev = Pe.json('pred/eval_grid.json'); G = {L: ev['grid'][str(L)] for L in Ls}
    truth = {L: dict(np.load(ext / 'truth' / f'eq_L{L}.npz')) for L in Ls}
    meth = {n: {L: Pe.npz(f'pred/{n}_eq_L{L}.npz') for L in Ls} for n in ecfg['methods']}
    meth.update({m: {L: Po.npz(f'pred/{m}_eq_L{L}.npz') for L in Ls} for m in ms})
    g = Pe.npz('pred/gpfss_points.npz'); meth['gpfss'] = {L: dict(U4=g[f'U4_L{L}'], m2=g[f'm2_L{L}']) for L in Ls}
    promised = {'gpfss': {L: g[f'promised_L{L}'] for L in Ls}}
    ref = ecfg.get('score_ref', next(iter(ecfg['methods'])))
    cross = {tuple(map(int, kk.split('_'))): T for kk, T in ev['cross'].items() if T}
    emus = [n for n, mc in ecfg['methods'].items() if mc.get('type') == 'p2']; xp = [(u, 'gpfss') for u in emus + list(ms)]
    xp += [(m, emu_i5(ecfg, mc['seed'])) for m, mc in ms.items() if emu_i5(ecfg, mc['seed'])]
    eq = score.score_eq(G, truth, meth, cross, tg.get('focus_T'), nb=cfg.get('nboot', 1000), ref=ref, promised=promised,
                        broad=tg['Ts'], penalty=ecfg.get('penalty'), stationarity=ecfg.get('stationarity'), extra_pairs=xp)
    nmin = tg.get('min_support_points', 5)
    eq['support_points'] = {f'L{L}': int(np.sum(np.asarray(g[f'promised_L{L}']) & np.isfinite(g[f'm2_L{L}']))) for L in Ls}
    eq['insufficient_support'] = {kk: vv < nmin for kk, vv in eq['support_points'].items()}
    res = dict(schema=SCHEMA['score'], task='i5', contract_seed=k, equilibrium=eq, notes=notes, our_lock=ours,
               external_lock=dict(ok=v_ext['ok'], sha=v_ext['lock_sha256']), external_truth_manifest=tm_ext,
               external_state_at_our_lock=Po.json('pred/external_state.json'),
               unit_identities={r: json.loads(ops.sidecar_path(base / r).read_text())['identity_sha'] for r in sorted(Po.rec['predictions']) if r.endswith('.npz')})
    if 'quench' in tg and all((ext / 'truth' / f'quench_L{L}.npz').exists() for L in tg['quench']['sizes']):
        q = tg['quench']; m4 = Pe.json('pred/m4.json')
        qt = {L: np.load(ext / 'truth' / f'quench_L{L}.npz')['m'] for L in q['sizes']}
        qm = {n: {L: Pe.npz(f'pred/{n}_quench_L{L}.npz')['m'] for L in q['sizes']} for n in ecfg['methods']}
        qm.update({m: {L: Po.npz(f'pred/{m}_quench_L{L}.npz')['m'] for L in q['sizes']} for m in ms})
        qm['m4'] = {L: np.asarray(m4['logm2'][f'L{L}']) for L in q['sizes']}
        res['quench'] = score.score_quench(qt, qm, nb=cfg.get('nboot', 1000), ref=ref)
    else:
        notes.append('quench truth missing: quench not scored')
    fz = ext / 'score.json'   # point values of the frozen methods must reproduce the frozen scorer (gate)
    diffs = []
    if fz.exists():
        fr = json.loads(fz.read_text())['equilibrium']['summary']
        for n in list(ecfg['methods']) + ['gpfss']:
            for kk, vv in fr.get(n, {}).items():
                if isinstance(vv, dict) and isinstance(vv.get('point'), (int, float)) and isinstance(eq['summary'][n].get(kk, {}).get('point'), (int, float)):
                    diffs.append(abs(vv['point'] - eq['summary'][n][kk]['point']))
    res['frozen_point_reproduction'] = frozen_gate(diffs, reason=None if fz.exists() else 'frozen score.json missing')
    res['binding'] = binding_now(cfg, out, 'i5', k)
    ops.atomic_write_bytes(base / 'score_i5.json', json.dumps(res, indent=1, default=score._f).encode())
    print('scored i5', k, notes, res['frozen_point_reproduction'], flush=True)
    return True


def i9_primaries(cfg, ic):
    """Prespecified additional primary specs (preregistration); the frozen protocol-study primary is kept first (re-bootstrap
    with the enlarged method set; the OFFICIAL frozen value stays the frozen score.json one, see frozen_official)."""
    pr = ic['primary']; ms = methods(cfg); out = [('frozen', pr, ic.get('replication_methods'))]
    for f in sorted(cfg['families']):
        units = [m for m, mc in ms.items() if mc['family'] == f]; s1 = f'{f}_s{min(cfg["model_seeds"])}'
        out.append((f'{f}_vs_fss_t', dict(pr, pair=[s1, 'fss_t']), units))
        for m in units:
            out.append((f'{m}_vs_{emu_i9(ms[m]["seed"])}', dict(pr, pair=[m, emu_i9(ms[m]['seed'])]), None))
    return out


def stage_score_i9(cfg, out, check=False):
    base = out / 'i9'
    if check:
        p = base / 'score_i9.json'
        return p.exists() and not binding_problems(cfg, out, 'i9', None, json.loads(p.read_text()))
    ops.fault('before_score')
    proto, ext, ic, ev, prots = i9_setup(cfg); notes = []
    if cfg.get('i9_protocols') or cfg.get('i9_eval_override'):
        notes.append('SMOKE: protocol subset / eval override')
    ours = our_integrity(base); require(ours['ok'], f'our lock {ours["problems"]}', cfg, notes)
    v = lock.verify(ext / 'LOCK.json', ext, CHECK_CODE); tmf = lock.verify_truth_manifest(ext, v['lock_sha256'])
    require(v['ok'] and tmf['ok'], f'external protocol run {ext} lock/truth manifest', cfg, notes)
    Pe = lock.Locked(ext / 'LOCK.json', ext); Po = lock.Locked(base / 'LOCK.json', base); tr = ext / 'truth'
    nb = cfg.get('nboot_i9', ic.get('nboot', 200)); rs = np.random.RandomState(20261017)
    Tc = Pe.json('pred/classical_info.json')['gpfss']['Tc']; ms = list(methods(cfg))
    res = dict(schema=SCHEMA['score'], task='i9', protocols={}, primaries={}, notes=notes, our_lock=ours,
               external_lock=dict(ok=v['ok'], sha=v['lock_sha256']), external_truth_manifest=tmf,
               external_state_at_our_lock=Po.json('pred/external_state.json'))
    for p in prots:
        for L in proto.sizes_of(p, ev):
            key = f"{p['name']}_L{L}"; t = dict(np.load(tr / f'truth_{key}.npz')); T = t['T']; B = t['m'].shape[1]
            K = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in ic['kernels']}; K.update({m: Po.npz(f'pred/{m}_{key}.npz') for m in ms})
            Q = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in ('relax', 'fss_t')}

            def errs(ti, ki):
                m2t, ect = (t['m'][:, ti] ** 2).mean(1), t['ec'][:, ti].mean(1)
                r = {n: proto.errors(p, T, (kk['m'][:, ki[n]] ** 2).mean(1), kk['ec'][:, ki[n]].mean(1), m2t, ect, Tc) for n, kk in K.items()}
                r.update({n: proto.errors(p, T, q['m2'], q['ec'], m2t, ect, Tc) for n, q in Q.items()}); return r
            point = errs(np.arange(B), {n: np.arange(kk['m'].shape[1]) for n, kk in K.items()})
            boots = [errs(score.strat_resample(rs, B), {n: score.strat_resample(rs, kk['m'].shape[1]) for n, kk in K.items()}) for _ in range(nb)]
            summ = {mm: {k_: dict(point=score._f(x), se=score._f(np.nanstd([b[mm][k_] for b in boots], ddof=1))) for k_, x in r.items()} for mm, r in point.items()}
            entry = dict(L=L, summary=summ)
            if p['kind'] == 'periodic':
                is_pr = ic['primary']['protocol'] == p['name'] and ic['primary']['L'] == L
                st0 = copy.deepcopy(rs); first = None
                for name, spec, rep in (i9_primaries(cfg, ic) if is_pr else [('none', None, None)]):
                    r_ = copy.deepcopy(st0)   # every primary sees IDENTICAL resamples and stationarity tests
                    cr = proto.cycles_report(p, t, dict(np.load(tr / f'pilot_{key}.npz')), K, Q, r_, nb, ic.get('periodic'), spec, replication=rep)
                    if first is None:
                        first = (cr, r_)
                    if spec is not None:
                        res['primaries'][name] = dict(primary=cr.get('primary'), distribution=cr.get('primary_distribution'))
                entry['cycles'] = {kk: vv for kk, vv in first[0].items() if kk not in ('primary', 'primary_distribution')}; rs = first[1]
            res['protocols'][key] = entry
    fz = ext / 'score.json'; diffs = []; extra_ok = True; reason = None
    if fz.exists():
        fr = json.loads(fz.read_text())
        for key, e in res['protocols'].items():
            for n in ic['kernels']:
                for k_, vv in fr['protocols'].get(key, {}).get('summary', {}).get(n, {}).items():
                    if vv.get('point') is not None and e['summary'][n][k_]['point'] is not None:
                        diffs.append(abs(vv['point'] - e['summary'][n][k_]['point']))
        fp = fr.get('primary_result', {}); rp = res['primaries'].get('frozen', {}).get('primary') or {}
        res['frozen_official'] = dict(source=str(Path(fz).name), sha256=lock.sha256(fz), primary_result=fp,
                                      note='OFFICIAL frozen protocol-study result (frozen scorer, frozen method set); never replaced by the re-bootstrap below')
        res['rebootstrap_frozen_pair'] = dict(primary=rp, note='same frozen pair re-scored with the enlarged method set (different resample stream); diagnostic only')
        if fp.get('point') is not None and rp.get('point') is not None:
            pd_ = abs(fp['point'] - rp['point']); extra_ok = pd_ <= FROZEN_TOL
            reason = None if extra_ok else f'frozen primary point differs by {pd_}'
        elif (fp.get('point') is None) != (rp.get('point') is None):
            notes.append('frozen primary availability differs between the official result and the re-bootstrap (preregistration section 5: both reported; not a gate failure)')
    res['frozen_point_reproduction'] = dict(frozen_gate(diffs, extra_ok, reason if fz.exists() else 'frozen score.json missing'))
    res['unit_identities'] = {r: json.loads(ops.sidecar_path(base / r).read_text())['identity_sha'] for r in sorted(Po.rec['predictions']) if r.endswith('.npz')}
    res['binding'] = binding_now(cfg, out, 'i9')
    ops.atomic_write_bytes(base / 'score_i9.json', json.dumps(res, indent=1, default=score._f).encode())
    print('scored i9', notes, res['frozen_point_reproduction'], flush=True)
    return True


# ------------------------------------------------------------------------------------------------ decision rules

def holm(ps):
    """Holm step-down adjusted p-values (dict name -> p)."""
    order = sorted(ps, key=lambda n: (ps[n], n)); m = len(order); adj = {}; run = 0.
    for i, n in enumerate(order):
        run = max(run, min(1., (m - i) * ps[n])); adj[n] = run
    return adj


def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _p(delta, se):
    if not _fin(delta) or not _fin(se) or se <= 0:
        return 1.
    return float(math.erfc(abs(delta / se) / math.sqrt(2)))


def threshold(n):
    """Unit-majority threshold: 7 of 9 (matched rule) or 2 of 3 (protocol rule); other n: ceil(0.7 n) (preregistration)."""
    return {9: 7, 3: 2}.get(n, int(math.ceil(.7 * n)))


UNIT_RE = re.compile(r'^([a-z0-9]+)_s(\d+)$')


def load_score(cfg, out, task, k=None):
    """(score or None, problems). Missing file, duplicate keys, stale / foreign schema, binding or gate failure and
    unknown baseline units all make the score unusable (its tests get p = 1, its units count against the claim)."""
    p = score_path(out, task, k)
    if not p.exists():
        return None, ['score file missing']
    try:
        sc = ops.read_json_strict(p)
    except Exception as e:   # noqa: BLE001
        return None, [f'unreadable score: {e}']
    try:
        bad = binding_problems(cfg, out, task, k, sc)
    except Exception as e:   # noqa: BLE001
        bad = [f'binding check failed: {e}']
    planned = set(methods(cfg)); fams = set(cfg['families'])
    names = set()
    if task == 'i5':
        for key in (sc.get('equilibrium') or {}).get('pair_contrasts', {}):
            names.add(key.split('__vs__')[0])
    else:
        for key in sc.get('primaries', {}):
            names.add(key.split('_vs_')[0])
    unknown = sorted(n for n in names if UNIT_RE.match(n) and UNIT_RE.match(n).group(1) in fams and n not in planned)
    if unknown:
        bad.append(f'unknown baseline units {unknown}')
    return (None if bad else sc), bad


def score_path(out, task, k=None):
    return (out / f's{k}' / 'score_i5.json') if task == 'i5' else (out / 'i9' / 'score_i9.json')


def decision_inputs(cfg, out):
    """Input binding of the decision: every planned score file (path + sha256, None = missing)."""
    r = {}
    for key, task, k in [(f'i5_s{k}', 'i5', k) for k in cfg['contract_seeds']] + [('i9', 'i9', None)]:
        p = score_path(out, task, k)
        r[key] = dict(path=str(p.relative_to(out)), sha256=lock.sha256(p) if p.exists() else None)
    return r


def decision_binding(cfg, out):
    return dict(schema=SCHEMA['decision'], inputs=decision_inputs(cfg, out), decide_code_sha=code_sha(DECIDE_CODE),
                cfg_sha=lock.sha256(out / 'cfg_effective.json') if (out / 'cfg_effective.json').exists() else None,
                decision_cfg=dict(decision=cfg.get('decision'), families=sorted(cfg['families']), model_seeds=list(cfg['model_seeds']),
                                  contract_seeds=list(cfg['contract_seeds'])))


def _decision_text(dec):
    """Canonical text of a decision as it is stored (json round trip, NaN kept as NaN)."""
    return ops.canon(json.loads(json.dumps(dec, default=score._f)))


def decision_problems(cfg, out):
    """READ-ONLY semantic check of decision.json: [] only if it exists, is final, and is EXACTLY the decision
    recomputed now from the current score files - whose validity (binding to our lock, external lock / truth manifest,
    scorer code, config, frozen-point gate) is re-verified by load_score - with the current input SHAs, decision code
    and decision config. A changed / deleted score, a changed locked prediction, a changed external truth binding or a
    changed rule makes the stored decision stale. Nothing is written."""
    p = out / 'decision.json'
    if not p.exists():
        return ['decision.json missing']
    try:
        rec = ops.read_json_strict(p)
    except Exception as e:   # noqa: BLE001
        return [f'decision.json unreadable: {e}']
    bad = []
    b0 = rec.get('_binding') or {}
    if b0.get('schema') != SCHEMA['decision']:
        return [f'decision schema {b0.get("schema")!r} (no input binding: stale or foreign decision)']
    now = compute_decision(cfg, out)
    for key, v in now['_binding']['inputs'].items():
        if (b0.get('inputs') or {}).get(key) != v:
            bad.append(f'input {key}: recorded {str((b0.get("inputs") or {}).get(key))[:90]} != now {str(v)[:90]}')
    for key in ('decide_code_sha', 'cfg_sha', 'decision_cfg'):
        if b0.get(key) != now['_binding'][key]:
            bad.append(f'binding {key} changed')
    if rec.get('_status') != 'final':
        bad.append(f'recorded status is not final ({str(rec.get("_status"))[:40]})')
    if now['_status'] != 'final':
        bad.append('recomputed decision is not final now: ' + '; '.join(f'{k}: {v[:3]}' for k, v in now['_validity'].items() if v)[:600])
    if _decision_text(rec) != _decision_text(now):
        diff = sorted(k for k in set(rec) | set(now) if _decision_text(rec.get(k)) != _decision_text(now.get(k)))
        bad.append(f'stored decision differs from the decision recomputed now (keys {diff})')
    return bad


def archive_decision(out, reason, new_sha=None):
    """Move decision.json to decision_history/ (never deleted, never silently overwritten) + HISTORY.jsonl record."""
    p = out / 'decision.json'
    if not p.exists():
        return None
    h = out / 'decision_history'; h.mkdir(parents=True, exist_ok=True); old = lock.sha256(p)
    dst = h / f'decision.{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.{time.time_ns() % 10 ** 9:09d}.{old[:12]}.json'
    ops.fence('archive decision'); os.replace(p, dst)
    with open(h / 'HISTORY.jsonl', 'a') as f:
        f.write(json.dumps(dict(utc=ops.utc(), archived=dst.name, old_sha256=old, new_sha256=new_sha, reason=reason)) + '\n')
    return dst


def stage_decide(cfg, out, check=False, retire=False):
    """check: read-only semantic check (True iff decision_problems == []). retire: move a stale decision.json to
    decision_history/ (when the check fails). Otherwise compute the decision; an existing
    different decision.json is archived first (never overwritten); an identical one is kept as is."""
    if check:
        return not decision_problems(cfg, out)
    if retire:
        bad = decision_problems(cfg, out)
        if bad and (out / 'decision.json').exists():
            print('retired stale decision ->', archive_decision(out, 'stale: ' + '; '.join(bad)[:2000]).name, flush=True)
        return True
    dec = compute_decision(cfg, out); p = out / 'decision.json'
    data = json.dumps(dec, indent=1, default=score._f).encode()
    if p.exists():
        try:
            same = _decision_text(ops.read_json_strict(p)) == _decision_text(dec)
        except Exception:   # noqa: BLE001
            same = False
        if not same:
            archive_decision(out, 'replaced by a recomputed decision: ' + '; '.join(decision_problems(cfg, out))[:2000], ops.sha_bytes(data))
    if not p.exists():
        ops.atomic_write_bytes(p, data)
    print(json.dumps({kk: vv.get('verdict') for kk, vv in dec.items() if isinstance(vv, dict) and 'verdict' in vv}, indent=1), dec['_status'], flush=True)
    return dec


def compute_decision(cfg, out):
    """The decision from the current score files (pure: reads only). Fixed 4-test Holm family, p = 1 for missing /
    invalid / unavailable tests (preregistration)."""
    ms = methods(cfg); fams = sorted(cfg['families']); stat = cfg['decision']['i5_stat']; ks = list(cfg['contract_seeds'])
    s1 = min(int(j) for j in cfg['model_seeds']); dec = {}; validity = {}
    i5 = {}
    for k in ks:
        i5[k], validity[f'i5_s{k}'] = load_score(cfg, out, 'i5', k)
    i9, validity['i9'] = load_score(cfg, out, 'i9')
    test_keys = [f'{t}_{f}' for t in ('I5', 'I9') for f in fams]   # FIXED family: always 2 x n_families tests
    heads = {}
    for f in fams:
        units = [m for m in ms if ms[m]['family'] == f]
        u5 = []
        for k in ks:
            sc = i5[k]; ecfg = ext_cfg(i5_dir(cfg, k))
            for m in units:
                e = emu_i5(ecfg, ms[m]['seed'])
                c = ((sc or {}).get('equilibrium', {}).get('pair_contrasts', {}).get(f'{m}__vs__{e}', {}) or {}).get(stat) if sc else None
                ok = c is not None and _fin(c.get('delta')) and _fin(c.get('se'))
                u5.append(dict(contract=k, method=m, delta=c['delta'] if ok else None, se=c['se'] if ok else None,
                               ci95=c.get('ci95') if ok else None, status='available' if ok else ('score invalid or missing' if sc is None else 'not available')))
        h = next(u for u in u5 if u['contract'] == ks[0] and u['method'] == f'{f}_s{s1}'); heads[f'I5_{f}'] = h
        dec[f'I5_{f}_vs_emu'] = dict(units=u5, headline=h, n_planned=len(u5), thr=threshold(len(u5)),
                                     n_emu_better=sum(1 for u in u5 if _fin(u['delta']) and u['delta'] > 0),
                                     n_baseline_better=sum(1 for u in u5 if _fin(u['delta']) and u['delta'] < 0))
        u5g = []
        for k in ks:
            sc = i5[k]
            for m in units:
                c = ((sc or {}).get('equilibrium', {}).get('pair_contrasts', {}).get(f'{m}__vs__gpfss', {}) or {}).get(stat) if sc else None
                ok = c is not None and _fin(c.get('delta'))
                u5g.append(dict(contract=k, method=m, delta_gpfss_minus_F=-c['delta'] if ok else None,
                                ci95=[-c['ci95'][1], -c['ci95'][0]] if ok and c.get('ci95') else None,
                                ratio_F_over_gpfss=c['variant_err'] / c['comparator_err'] if ok and c.get('comparator_err') else None))
        ins = (i5[ks[0]] or {}).get('equilibrium', {}).get('insufficient_support', {}).get('L' + stat.split('_L')[1]) if i5[ks[0]] else None
        nb_ = sum(1 for u in u5g if _fin(u['delta_gpfss_minus_F']) and u['delta_gpfss_minus_F'] > 0)
        hg = next(u for u in u5g if u['contract'] == ks[0] and u['method'] == f'{f}_s{s1}')
        dec[f'I5_{f}_vs_gpfss'] = dict(units=u5g, insufficient_support=ins, n_better=nb_, thr=threshold(len(u5g)),
                                       verdict='not available (score invalid or missing)' if i5[ks[0]] is None else (
                                           'insufficient_support' if ins else ('baseline beats GP-FSS' if _fin(hg['delta_gpfss_minus_F']) and hg['delta_gpfss_minus_F'] > 0 and nb_ >= threshold(len(u5g)) else 'tie or worse')),
                                       closure_2x=bool(hg['ratio_F_over_gpfss'] is not None and hg['ratio_F_over_gpfss'] >= 2))
        u9 = []
        for m in units:
            e = emu_i9(ms[m]['seed']); pr = ((i9 or {}).get('primaries', {}).get(f'{m}_vs_{e}') or {}).get('primary') or {}
            ok = i9 is not None and _fin(pr.get('point')) and _fin(pr.get('sd')) and not pr.get('status')
            u9.append(dict(method=m, vs=e, delta=pr['point'] if ok else None, se=pr['sd'] if ok else None, ci95=pr.get('ci95') if ok else None,
                           status='available' if ok else ('score invalid or missing' if i9 is None else (pr.get('status') or 'not available'))))
        h9 = next(u for u in u9 if u['method'] == f'{f}_s{s1}'); heads[f'I9_{f}'] = h9
        dec[f'I9_{f}_vs_emu'] = dict(units=u9, headline=h9, n_planned=len(u9), thr=threshold(len(u9)),
                                     n_emu_better=sum(1 for u in u9 if _fin(u['delta']) and u['delta'] > 0),
                                     n_baseline_better=sum(1 for u in u9 if _fin(u['delta']) and u['delta'] < 0))
        pf = (i9 or {}).get('primaries', {}).get(f'{f}_vs_fss_t') or {}; hd = pf.get('primary') or {}; dist = pf.get('distribution') or {}
        nbt = sum(1 for u in dist.get('units', []) if _fin(u.get('delta')) and u['delta'] < 0)
        dec[f'I9_{f}_vs_fss_t'] = dict(headline=hd, distribution=dist, n_better=nbt,
                                       verdict='not available (score invalid or missing)' if i9 is None else (
                                           'win' if hd.get('ci95') and _fin(hd['ci95'][1]) and hd['ci95'][1] < 0 and nbt >= 2 else 'no win shown'))
    ps = {t: _p(heads[t]['delta'], heads[t]['se']) for t in test_keys}
    adj = holm(ps)
    for t in test_keys:
        task, f = t.split('_', 1); d = dec[f'{t}_vs_emu']; h = d['headline']; pa = adj[t]
        d['p_raw'] = ps[t]; d['p_holm'] = pa; d['holm_family'] = test_keys
        if _fin(h['delta']) and h['delta'] > 0 and pa < .05 and d['n_emu_better'] >= d['thr']:
            d['verdict'] = 'emulator better'
        elif _fin(h['delta']) and h['delta'] < 0 and pa < .05 and d['n_baseline_better'] >= d['thr']:
            d['verdict'] = 'baseline better'
        else:
            d['verdict'] = 'no reliable ordering'
    complete = all(v == [] for v in validity.values())
    dec['_status'] = 'final' if complete else 'PARTIAL - progress only, not a confirmatory result (missing or invalid score files)'
    dec['_validity'] = validity
    dec['_holm_family'] = dict(tests=test_keys, size=len(test_keys), p_raw=ps, p_holm=adj)
    dec['_scope'] = ('Result statement is limited to: this training/selection budget, this information contract (matched-comparison contract '
                     f'seeds {ks}), the common staged categorical output, and these two backbones (dilres, mpnn). The protocol comparison was '
                     'added after the protocol-study result was known (prospectively fixed baseline comparison, not blind).')
    if i9 is not None and i9.get('frozen_official'):
        dec['I9_frozen_official'] = i9['frozen_official']
    dec['_rules'] = 'preregistration section 6 (fixed denominators and fixed 4-test Holm family; missing / not-available / invalid units count against the claim)'
    dec['_binding'] = decision_binding(cfg, out)
    return dec


# ------------------------------------------------------------------------------------------------ main

def plan_jobs(cfg, out_rel='OUT'):
    """Job units: select per candidate, build per (contract, method), matched rollouts per (family, seed, part=L or quench),
    protocol rollouts per (family, seed, protocol), then lock -> score per task, decide. deps + memory estimates for admission."""
    ts = train_settings(cfg, cfg['contract_seeds'][0]); s = ts['selection']; J = []; mem = cfg.get('mem_estimates_GiB', {})
    est = lambda kind, m: float(mem.get(f'{kind}_{methods(cfg)[m]["family"]}', mem.get(kind, 8.)))
    on_gpu = exec_cfg(cfg)['device'] == 'cuda'
    add = lambda jid, args, deps, kind, gpu=True, mgib=0.: J.append(dict(id=jid, args=args, deps=deps, kind=kind, gpu=bool(gpu and on_gpu), mem_GiB=mgib))
    k0 = cfg['i9_contract_seed']; i9_ids = []
    for k in cfg['contract_seeds']:
        roll_ids = []
        for m in methods(cfg):
            cids = []
            for p in cfg['noise_grid']:
                for lr in s['lr']:
                    for it in s['iters']:
                        jid = f's{k}_select_{m}_n{p:g}_lr{lr:g}_it{it}'; cids.append(jid)
                        add(jid, ['select', '--k', str(k), '--method', m, '--cand', f'{lr:g},{it},{p:g}'], [], 'select', mgib=est('train', m))
            add(f's{k}_build_{m}', ['build', '--k', str(k), '--method', m], cids, 'build', mgib=est('train', m))
            for part in i5_parts(cfg, k):
                jid = f's{k}_i5_{m}_{part}'; roll_ids.append(jid)
                add(jid, ['i5roll', '--k', str(k), '--method', m, '--part', part], [f's{k}_build_{m}'], 'i5roll', mgib=est(f'i5_{part}', m))
            if int(k) == int(k0):
                proto, ext, ic, ev, prots = i9_setup(cfg)
                for p in prots:
                    jid = f'i9_{m}_{p["name"]}'; i9_ids.append(jid)
                    add(jid, ['i9roll', '--method', m, '--protocol', p['name']], [f's{k}_build_{m}'], 'i9roll', mgib=est('i9', m))
        add(f's{k}_lock', ['lock', '--task', 'i5', '--k', str(k)], roll_ids, 'lock', gpu=False)
        add(f's{k}_score', ['score', '--task', 'i5', '--k', str(k)], [f's{k}_lock'], 'score', gpu=False)
    add('i9_lock', ['lock', '--task', 'i9'], i9_ids, 'lock', gpu=False)
    add('i9_score', ['score', '--task', 'i9'], ['i9_lock'], 'score', gpu=False)
    add('decide', ['decide'], [f's{k}_score' for k in cfg['contract_seeds']] + ['i9_score'], 'decide', gpu=False)
    return J


def stage_plan(cfg, out):
    J = plan_jobs(cfg)
    print('\n'.join(' '.join(j['args']) for j in J)); print(len(J), 'jobs', file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['select', 'build', 'i5roll', 'i9roll', 'lock', 'score', 'decide', 'invalidate', 'plan'])
    ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--k', type=int); ap.add_argument('--method'); ap.add_argument('--cand'); ap.add_argument('--part'); ap.add_argument('--protocol')
    ap.add_argument('--task', choices=['i5', 'i9']); ap.add_argument('--check', action='store_true')
    ap.add_argument('--retire', action='store_true', help='decide only: move a stale decision.json to decision_history/')
    ap.add_argument('--no-code-hash', action='store_true', help='lock verification skips code-file hashes')
    a = ap.parse_args(argv); out = Path(a.out).resolve(); cfg, cfg_path = load_cfg(a.cfg, out); t0 = time.time()
    global CHECK_CODE
    CHECK_CODE = not a.no_code_hash
    cap = os.environ.get('MLB_MEM_CAP_GIB')   # optional allocator cap (GiB)
    if cap and DEV.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1., float(cap) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    if a.method is not None and a.method not in methods(cfg):
        raise ValueError(f'unknown method {a.method}')
    try:
        if a.stage == 'select': r = stage_select(cfg, out, a.k, a.method, a.cand, a.check)
        elif a.stage == 'build': r = stage_build(cfg, out, a.k, a.method, a.check)
        elif a.stage == 'i5roll': r = stage_i5roll(cfg, out, a.k, a.method, a.part, a.check)
        elif a.stage == 'i9roll': r = stage_i9roll(cfg, out, a.method, a.protocol, a.check)
        elif a.stage == 'lock': r = stage_lock(cfg, out, cfg_path, a.task, a.k, a.check)
        elif a.stage == 'score': r = (stage_score_i5(cfg, out, a.k, a.check) if a.task == 'i5' else stage_score_i9(cfg, out, a.check))
        elif a.stage == 'decide':
            r = stage_decide(cfg, out, a.check, a.retire)
            r = r if isinstance(r, bool) else r.get('_status') == "final"
        elif a.stage == 'invalidate': stage_invalidate(cfg, out, a.task, a.k); r = True
        else: stage_plan(cfg, out); r = True
    except torch.cuda.OutOfMemoryError as e:
        print('OOM', e, file=sys.stderr, flush=True); sys.exit(EXIT_OOM)
    except ops.FencedError as e:   # this attempt lost its runner claim: nothing was committed
        print('FENCED', e, file=sys.stderr, flush=True); sys.exit(ops.EXIT_FENCED)
    finally:
        if DEV.startswith('cuda') and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()   # return cached blocks after each GPU stage (the process exits next)
    if a.check:
        print('check', a.stage, 'done' if r else 'not done', flush=True); sys.exit(0 if r else EXIT_NOT_DONE)
    key = '_'.join(str(x).replace(',', '-') for x in (a.stage, a.task, a.k, a.method, a.cand, a.part, a.protocol) if x is not None)
    (out / 'timing').mkdir(exist_ok=True)   # one file per job (parallel jobs never write the same file)
    ops.atomic_write_json(out / 'timing' / f'{key}.json', dict(seconds=time.time() - t0, utc=ops.utc(), device=DEV, host='node'))


if __name__ == '__main__':
    main()
