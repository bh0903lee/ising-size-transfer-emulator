"""G1, Potts task: the dilated-ResNet and message-passing backbones on the 3-state Potts contract, evaluated on the
temperature protocols of the Potts emulator's protocol run (PLAN.md).

Usage:  python pbb.py <stage> --cfg CFG --out OUT [--method M] [--cand lr,iters,noise] [--protocol NAME] [--L L] [--check]
  select  --method M --cand lr,iters,noise   train ONE selection candidate (identity-checked cache)
  build   --method M                         selection per noise level (rollout_val, one edge expansion) -> net + manifest
  roll    --method M --protocol NAME --L L   resumable protocol rollout of the selected net -> pred/<M>_<NAME>_L<L>.npz
  lock                                       verifies every identity, then h2hlib.lock.create (pred/** + code + config)
  score                                      joint re-score with the frozen estimators against the external protocol run
  plan                                       print the job list
  --check: exit 0 if the stage's outputs exist and verify against the CURRENT identities, 3 otherwise (no computation).

REUSED UNCHANGED (import only): pottslib.select.select_and_train (rollout_val rule, one edge expansion; calls
h2hlib.kernels.chain_split / train_candidate), pottslib.rollout.run_protocol (emulator branch), pottslib.contract.Contract,
pottslib.guard (atomic outputs + sidecars, checkpoints), h2hlib.lock, proto.errors / proto.cycles_report (through
pottslib.protoreuse), potts_proto.sizes_of / burn_of, h2h.effective_cfg. The models are bjplib.pmodels.PottsBackbone
(PottsEmu with the unchanged mlblib trunk).

THE EMULATOR SIDE IS A CONFIG ENTRY (cfg['reference']): eq_run (contract + the emulator's training / selection settings,
read from its cfg_effective.json, method ref_method), proto_run (protocols, chains, burn, emulator and classical
predictions, reference data) and emu_of_seed (which emulator unit a backbone seed is paired with). Nothing about the
emulator's structure or checkpoints is hard-coded here.

INFORMATION / ORDER. select, build, roll and lock run under bjplib.truthguard (they cannot open any reference file, any
result file of the external runs, or anything under pred/ of the external runs). The reference of the
Potts task already exists; our predictions are fixed by OUT/LOCK.json (sha256 of every prediction, code and config file,
appended to two ledgers) and only then may `score` open the reference. `score` requires our lock to verify.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bjplib  # noqa: E402
from bjplib import truthguard  # noqa: E402

PRODUCTION = ('select', 'build', 'roll', 'lock')


def _early_guard(argv):
    """Production stages run with the reference guard installed BEFORE any frozen module is imported and before any task
    file is read (PLAN.md 7). Only our own config file is read here (the paths of the two external runs)."""
    if len(argv) < 2 or argv[1] not in PRODUCTION:
        return
    cfg = json.loads(Path(argv[argv.index('--cfg') + 1]).read_text()); out = Path(argv[argv.index('--out') + 1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    rp = lambda q: Path(q) if Path(q).is_absolute() else (HERE / q).resolve()
    ext = [rp(cfg['reference']['eq_run']), rp(cfg['reference']['proto_run'])]
    truthguard.install(bjplib.NEXT, ext_runs=ext, pred_closed=ext, log_dir=out, stage=f'potts:{argv[1]}' + (':check' if '--check' in argv else ''))


if __name__ == '__main__':
    _early_guard(sys.argv)
from bjplib import divergence as DV  # noqa: E402
from bjplib import pmodels as PM  # noqa: E402  (puts ml_baselines, potts and the frozen folders on sys.path)
from pottslib import guard as G_  # noqa: E402
from pottslib import protoreuse as PR  # noqa: E402
from pottslib import rollout as R  # noqa: E402
from pottslib import select as PS  # noqa: E402
from pottslib.contract import Contract, contract_id  # noqa: E402
from pottslib.sim import DEV  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.kernels import _cand_name  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402
import h2h  # noqa: E402  (effective_cfg only)

LIB = HERE / 'bjplib'
_P = bjplib.POTTS / 'pottslib'; _H = bjplib.H2H / 'h2hlib'
TRAIN_CODE = [HERE / 'pbb.py', LIB / '__init__.py', LIB / 'pmodels.py', LIB / 'divergence.py', bjplib.MLB / 'mlblib' / 'models.py', _P / '__init__.py',
              _P / 'contract.py', _P / 'emu.py', _P / 'sim.py', _P / 'select.py', _P / 'rollout.py', _H / '__init__.py',
              _H / 'kernels.py', _H / 'sim.py']
ROLL_CODE = TRAIN_CODE + [_P / 'guard.py', _P / 'protoreuse.py', bjplib.PROTO / 'proto.py']
SCORER_CODE = [HERE / 'pbb.py', _P / 'protoreuse.py', bjplib.PROTO / 'proto.py', _H / 'score.py', _H / 'lock.py']
OUR_CODE = [HERE / 'pbb.py', LIB / '__init__.py', LIB / 'pmodels.py', LIB / 'truthguard.py']
SCHEMA = dict(cand='pbb_cand_v1', build='pbb_build_v1', net='pbb_net_manifest_v1', roll='pbb_roll_v1', score='pbb_score_v1')
FROZEN_TOL = 1e-9
EXIT_NOT_DONE = 3


class ProvenanceError(RuntimeError):
    pass


class NonFinite(RuntimeError):
    """Non-finite values in a loss, score or rollout (GPU fault policy): exit 77, outputs set aside, rerun on another card."""


EXIT_NONFINITE = 77
EXIT_DIVERGED = 78


class Diverged(RuntimeError):
    """A candidate's non-finite result was reproduced on a second card: genuine divergence, recorded (exit 78)."""


def _isfin(x):
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def set_aside(out, files, why):
    """Move files to OUT/nonfinite/<stamp>/ with a reason (never deleted)."""
    import shutil
    d = Path(out) / 'nonfinite' / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{os.getpid()}"; d.mkdir(parents=True, exist_ok=True); moved = []
    for f in files:
        f = Path(f)
        if f.exists():
            shutil.move(str(f), str(d / f.name)); moved.append(f.name)
    G_.atomic_write_json(d / 'REASON.json', dict(reason=why, moved=moved, card=os.environ.get('BJP_CARD')))
    return moved


def _f(x):
    try:
        x = float(x); return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def code_sha(files):
    """{path relative to studies: sha256} (two files named sim.py exist, so names alone are not used)."""
    return {str(Path(f).resolve().relative_to(bjplib.NEXT.resolve())): G_.sha256(f) for f in files}


# ------------------------------------------------------------------------------------------------ config
def rpath(p):
    p = Path(p); return p if p.is_absolute() else (HERE / p).resolve()


def ref_dirs(cfg):
    r = cfg['reference']; return rpath(r['eq_run']), rpath(r['proto_run'])


def ext_cfg(d):
    return json.loads((Path(d) / 'cfg_effective.json').read_text())


def check_cfg(cfg):
    r = cfg.get('reference') or {}
    for k in ('eq_run', 'proto_run', 'ref_method', 'emu_of_seed'):
        if k not in r:
            raise ValueError(f'cfg.reference.{k} missing')
    for k in ('selection_override', 'eval_override', 'allow_external_integrity_failure', 'smoke_data_subsample'):
        if cfg.get(k) and not cfg.get('smoke'):
            raise ValueError(f'cfg.{k} is allowed only with "smoke": true (plumbing tests)')
    eq, pr = ref_dirs(cfg); pc = ext_cfg(pr)
    if (bjplib.POTTS / pc['eq_run']).resolve() != eq.resolve():
        raise ProvenanceError(f"the protocol run was made on {pc['eq_run']}, not on cfg.reference.eq_run {eq}")
    lock.check_method_names(list(units(cfg)))
    clash = set(units(cfg)) & (set(pc['kernels']) | {'relax', 'fss_t'})
    if clash:
        raise ValueError(f'unit names collide with methods of the external run: {sorted(clash)}')
    for j in cfg['model_seeds']:
        if r['emu_of_seed'].get(str(j)) not in pc['kernels']:
            raise ValueError(f"reference.emu_of_seed[{j}] = {r['emu_of_seed'].get(str(j))!r} is not a kernel of the protocol run")


def units(cfg):
    """Planned units in canonical order (family alias, seed). The alias is the key of cfg['families']; unit names become
    RNG labels and file prefixes, so the aliases are chosen to be unique to this study (PLAN.md, seeds)."""
    ms = sorted((a, int(j)) for a in cfg['families'] for j in cfg['model_seeds'])
    return {f'{a}_s{j}': dict(alias=a, seed=j, arch=dict(cfg['families'][a])) for a, j in ms}


def exec_cfg(cfg):
    return dict(dict(device='cuda', ckpt_every_s=900., max_sites=None, train_ckpt_sites=0), **(cfg.get('exec') or {}))


def check_device(cfg):
    want = exec_cfg(cfg)['device']
    if DEV.split(':')[0] != want:
        raise RuntimeError(f'production stage on device {DEV} but cfg exec.device = {want}')


def train_settings(cfg):
    """The emulator's own settings, READ from the eq run (never copied into our config)."""
    eq, _ = ref_dirs(cfg); mc = ext_cfg(eq)['methods'][cfg['reference']['ref_method']]
    sel = copy.deepcopy(mc['selection'])
    if cfg.get('selection_override'):
        sel.update(cfg['selection_override'])
    if sel.get('criterion') != 'rollout_val':
        raise RuntimeError('the reference selection criterion must be rollout_val')
    return dict(train_sizes=list(mc['train_sizes']), train_on_quench=bool(mc.get('train_on_quench', False)),
                quench_fraction=float(mc.get('quench_fraction', .25)), selection=sel, ref_method=cfg['reference']['ref_method'],
                smoke_data_subsample=cfg.get('smoke_data_subsample'),
                ref_variant=mc.get('variant', 'AR4-RF5'), ref_hidden=int(mc.get('hidden', 64)), ref_selection_unmodified=not cfg.get('selection_override'))


def ref_params(cfg, ts):
    """Parameter count of the emulator structure the budget is measured against: cfg.reference.n_params if given (a
    structure pottslib.emu cannot build), else the eq run's reference method built by pottslib.emu (variant, hidden)."""
    n = cfg['reference'].get('n_params')
    return int(n) if n else PM.emulator_params(ts['ref_variant'], ts['ref_hidden'])


def contract_of(cfg, verify=True):
    return Contract(ref_dirs(cfg)[0] / 'contract', verify=verify)


def centre_of(C):
    return float(C.meta['pilot']['centre'])


def protocols(cfg):
    """(protocol list, eval dict) of the external protocol run (optionally a named subset: cfg['protocols'])."""
    pc = ext_cfg(ref_dirs(cfg)[1]); ev = dict(pc['eval'], **(cfg.get('eval_override') or {}))
    ps = [p for p in pc['protocols'] if not cfg.get('protocols') or p['name'] in cfg['protocols']]
    if cfg.get('protocols') and len(ps) != len(cfg['protocols']):
        raise ValueError('cfg.protocols names a protocol the external run does not have')
    return ps, ev


def sizes_of(p, ev):
    return list(p.get('sizes', ev['sizes']))


def burn_of(p, ev):
    return int(p.get('burn', ev['burn']))


def backend(cfg, arch):
    e = exec_cfg(cfg)
    return dict(device=e['device'], torch=torch.__version__, max_sites=e['max_sites'], train_ckpt_sites=int(e['train_ckpt_sites'] or 0),
                compile=bool(arch.get('compile', False)), precision='float32')


def factory(cfg, arch, noise, centre):
    e = exec_cfg(cfg)
    return lambda: PM.build(arch, noise, centre, e['max_sites'], e['train_ckpt_sites'])


def refuse_after_lock(out, what):
    if (Path(out) / 'LOCK.json').exists():
        raise RuntimeError(f'{what}: LOCK.json exists - production stages are refused after the lock')


def work(out):
    return Path(out) / 'work'


# ------------------------------------------------------------------------------------------------ selection
def noise_dir(out, m, p):
    return Path(out) / 'pred' / f'sel_{m}' / f'noise{p:g}'


def cand_identity(cfg, m, p, lr, it):
    u = units(cfg)[m]; ts = train_settings(cfg); sel = ts['selection']; eq, _ = ref_dirs(cfg); C = contract_of(cfg, verify=False)
    return dict(schema=SCHEMA['cand'], contract_id=contract_id(eq / 'contract'), method=m, arch=dict(u['arch'], noise=float(p)), seed=int(u['seed']),
                lr=float(lr), iters=int(it), centre=centre_of(C),
                train=dict(train_sizes=ts['train_sizes'], train_on_quench=ts['train_on_quench'], quench_fraction=ts['quench_fraction'],
                           smoke_data_subsample=ts['smoke_data_subsample']),
                split=dict(val_frac=sel.get('val_frac', .25), split_seed=sel.get('split_seed', 20261020)), eval_every=sel.get('eval_every'),
                criterion=sel.get('criterion'), rollout=sel.get('rollout'), code=code_sha(TRAIN_CODE), backend=backend(cfg, u['arch']))


def cand_files(nd, lr, it):
    n = _cand_name(lr, it); return [nd / f'{n}.pt', nd / f'{n}.json']


def marker(nd, lr, it):
    return nd / f'{_cand_name(lr, it)}.identity.json'


def cand_problems(cfg, out, m, p, lr, it):
    nd = noise_dir(out, m, p); mk = marker(nd, lr, it)
    try:
        rec = json.loads(mk.read_text())
    except (OSError, ValueError):
        return ['no readable identity marker']
    bad = []
    if rec.get('identity_sha') != G_.sha_obj(cand_identity(cfg, m, p, lr, it)):
        bad.append('candidate identity changed (contract / split / arch / noise / settings / code / backend)')
    if rec.get('status') != 'done':
        bad.append('candidate not finalised')
    for f in cand_files(nd, lr, it):
        if not f.exists() or rec.get('files', {}).get(f.name) != G_.sha256(f):
            bad.append(f'candidate file {f.name} missing or changed')
    return bad


def prepare_cand(cfg, out, m, p, lr, it):
    """Before the frozen cache can reuse a candidate: files that do not verify against the current identity (or have no
    marker, or are partial) are moved to work/invalidated/ with a reason. True if a verified candidate is in place."""
    nd = noise_dir(out, m, p); nd.mkdir(parents=True, exist_ok=True); fs = cand_files(nd, lr, it) + [marker(nd, lr, it)]
    if not any(f.exists() for f in fs):
        return False
    bad = cand_problems(cfg, out, m, p, lr, it)
    if not bad:
        return True
    for f in fs + sorted(nd.glob(f'{_cand_name(lr, it)}.roll_*.json')):
        if f.exists():
            G_.invalidate(f, work(out), f'candidate {m} noise {p:g} {_cand_name(lr, it)}: ' + '; '.join(bad))
    return False


def finalize_cand(cfg, out, m, p, lr, it):
    G_.check_fence(f'candidate {m} {p:g} {lr:g},{it}')
    nd = noise_dir(out, m, p); fs = cand_files(nd, lr, it)
    if not all(f.exists() for f in fs):
        return
    mk = marker(nd, lr, it); ident = cand_identity(cfg, m, p, lr, it); files = {f.name: G_.sha256(f) for f in fs}
    old = None
    try:
        old = json.loads(mk.read_text())
    except (OSError, ValueError):
        pass
    if old and old.get('status') == 'done' and old.get('identity_sha') == G_.sha_obj(ident) and old.get('files') == files:
        return
    G_.atomic_write_json(mk, dict(status='done', identity=ident, identity_sha=G_.sha_obj(ident), files=files, written_utc=G_.utc(),
                                  host=os.uname().nodename, device=DEV))


def potential_candidates(sel):
    """Base grid + every candidate the single edge expansion of the frozen rule could add."""
    lrs, its = list(sel['lr']), list(sel['iters']); c = {(float(a), int(b)) for a in lrs for b in its}
    if sel.get('expand_on_edge', True):
        if len(lrs) > 1:
            c |= {(max(lrs) * 4, int(b)) for b in its} | {(min(lrs) / 4, int(b)) for b in its}
        if len(its) > 1:
            c |= {(float(a), max(its) * 2) for a in lrs}
    return sorted(c)


def training_data(C, ts):
    data = C.training_data(ts['train_sizes'], quench=ts['train_on_quench']); sub = ts.get('smoke_data_subsample')
    if sub:   # plumbing tests only (check_cfg refuses it without "smoke": true): first frames, every n-th chain
        data = [(fr[:int(sub['frames']), ::int(sub['chain_stride'])], T[::int(sub['chain_stride'])], kind) for fr, T, kind in data]
    return data


def stage_select(cfg, out, m, cand, check=False):
    lr, it, p = cand.split(','); lr, it, p = float(lr), int(it), float(p)
    if p not in [float(x) for x in cfg['noise_grid']]:
        raise ValueError(f'noise {p} not in the grid {cfg["noise_grid"]}')
    if check:
        return not cand_problems(cfg, out, m, p, lr, it)
    refuse_after_lock(out, 'select'); check_device(cfg)
    if prepare_cand(cfg, out, m, p, lr, it):
        print('candidate already done', m, cand, flush=True); return True
    u = units(cfg)[m]; ts = train_settings(cfg); C = contract_of(cfg)
    _, rec = PS.select_and_train(factory(cfg, u['arch'], p, centre_of(C)), training_data(C, ts), ts['selection'], u['seed'], ts['quench_fraction'],
                                 cache=noise_dir(out, m, p), only=(lr, it))
    if not (_isfin(rec.get('val_nll')) and _isfin(rec.get('train_loss_last100'))):
        nd = noise_dir(out, m, p); n = _cand_name(lr, it)
        cards = DV.register(out, m, p, n, dict(val_nll=str(rec.get('val_nll')), train_loss_last100=str(rec.get('train_loss_last100'))))
        if DV.reproduced(cards):
            DV.mark(nd, n, ts['selection'], cards); finalize_cand(cfg, out, m, p, lr, it)
            raise Diverged(f'candidate {m} {p:g} {n}: non-finite on cards {cards}: genuine divergence, scored +inf')
        set_aside(out, cand_files(nd, lr, it) + sorted(nd.glob(f'{n}.roll_*.json')), f'candidate {m} {p:g} {n}: non-finite val_nll / training loss')
        raise NonFinite(f'candidate {m} {p:g} {n}: non-finite val_nll {rec.get("val_nll")} / training loss {rec.get("train_loss_last100")}')
    finalize_cand(cfg, out, m, p, lr, it)
    print('candidate', m, lr, it, p, 'val_nll', rec['val_nll'], 'train_s', round(rec.get('train_s', 0), 1), flush=True)
    return True


def build_identity(cfg, m):
    u = units(cfg)[m]; ts = train_settings(cfg); eq, _ = ref_dirs(cfg); C = contract_of(cfg, verify=False)
    return dict(schema=SCHEMA['build'], contract_id=contract_id(eq / 'contract'), method=m, arch=u['arch'], seed=int(u['seed']), centre=centre_of(C),
                train_settings=ts, noise_grid=[float(x) for x in cfg['noise_grid']], param_budget_rel=cfg.get('param_budget_rel', .25), ref_params=ref_params(cfg, ts),
                rule='per noise level: pottslib.select.select_and_train (rollout_val, one edge expansion); overall: min rollout_val score, ties -> smaller noise',
                code=code_sha(TRAIN_CODE), backend=backend(cfg, u['arch']))


def failed_path(out, m):
    return Path(out) / 'pred' / f'{m}_TRAINING_FAILED.json'


def training_failed(cfg, out, m):
    """True if the unit has a valid training-failure record (bound to the current build identity)."""
    f = failed_path(out, m)
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text()).get('build_identity_sha') == G_.sha_obj(build_identity(cfg, m))
    except ValueError:
        return False


def net_problems(cfg, out, m):
    pred = Path(out) / 'pred'; net = pred / f'net_{m}.pt'; mp = pred / f'net_{m}.manifest.json'
    if not net.exists() or not mp.exists():
        return [f'{m}: net or manifest missing']
    try:
        man = json.loads(mp.read_text())
    except ValueError:
        return [f'{m}: manifest unreadable']
    bad = []
    if man.get('schema') != SCHEMA['net']:
        return [f'{m}: manifest schema {man.get("schema")}']
    if G_.sha256(net) != man['net_sha256']:
        bad.append(f'{m}: net hash differs from manifest')
    if man.get('build_identity_sha') != G_.sha_obj(build_identity(cfg, m)):
        bad.append(f'{m}: build identity changed (contract / arch / settings / code / backend)')
    for rel, h in man.get('parents', {}).items():
        f = pred / rel
        if not f.exists() or G_.sha256(f) != h:
            bad.append(f'{m}: parent candidate file {rel} missing or changed')
    sj = pred / f'{m}_selection.json'
    if not sj.exists() or G_.sha256(sj) != man.get('selection_sha256'):
        bad.append(f'{m}: selection record missing or changed')
    ch = man.get('chosen_candidate')
    if not ch or not (pred / ch).exists() or state_digest(pred / ch) != man.get('state_digest') or state_digest(net) != man.get('state_digest'):
        bad.append(f'{m}: net weights are not those of the selected candidate')
    return bad


def state_digest(path):
    import hashlib
    sd = torch.load(path, map_location='cpu'); h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def stage_build(cfg, out, m, check=False):
    if check:
        return training_failed(cfg, out, m) or not net_problems(cfg, out, m)
    refuse_after_lock(out, 'build'); check_device(cfg)
    pred = Path(out) / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    fs = [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json']
    if any(f.exists() for f in fs):
        bad = net_problems(cfg, out, m)
        if not bad:
            print('net already built and valid', m, flush=True); return True
        for f in fs:
            if f.exists():
                G_.invalidate(f, work(out), 'net rejected: ' + '; '.join(bad))
    u = units(cfg)[m]; ts = train_settings(cfg); C = contract_of(cfg); c0 = centre_of(C); data = training_data(C, ts)
    ref_n = ref_params(cfg, ts); per = {}; models_ = {}; t0 = time.time(); diverged = {}
    for p in [float(x) for x in cfg['noise_grid']]:
        nd = noise_dir(out, m, p)
        while True:   # divergence rule (bjplib/divergence.py): unmarked non-finite candidates -> retry elsewhere or mark (+inf)
            for lr, it in potential_candidates(ts['selection']):
                prepare_cand(cfg, out, m, p, lr, it)
            kmod, rec = PS.select_and_train(factory(cfg, u['arch'], p, c0), data, ts['selection'], u['seed'], ts['quench_fraction'], cache=nd)
            byname = {c['name']: c for c in rec['candidates']}
            bad = sorted({c['name'] for c in rec['candidates'] if not DV.is_marked(c) and not _isfin(c.get('val_nll'))}
                         | {n for n, r in rec['rollout_val'].items() if not r.get('diverged') and not _isfin(r.get('score'))})
            if not bad:
                break
            newly = []
            for n in bad:
                cards = DV.register(out, m, p, n, dict(val_nll=str(byname.get(n, {}).get('val_nll')), rollout_val=str(rec['rollout_val'].get(n, {}).get('score'))))
                if not DV.reproduced(cards):
                    set_aside(out, [nd / f'{n}.pt', nd / f'{n}.json', nd / f'{n}.identity.json'] + sorted(nd.glob(f'{n}.roll_*.json')),
                              f'build {m} noise {p:g}: non-finite val_nll / rollout_val of {n}')
                    raise NonFinite(f'build {m} noise {p:g}: non-finite values in {n}')
                newly.append((n, cards))
            for n, cards in newly:   # reproduced on a second card: genuine divergence, scored +inf; selection is re-run
                DV.mark(nd, n, ts['selection'], cards); c = byname[n]; finalize_cand(cfg, out, m, p, c['lr'], c['iters'])
        diverged[f'{p:g}'] = [c['name'] for c in rec['candidates'] if DV.is_marked(c)]
        for c in rec['candidates']:
            finalize_cand(cfg, out, m, p, c['lr'], c['iters'])
        sc = rec['rollout_val'][rec['chosen']['name']]['score']
        per[f'{p:g}'] = dict(record=rec, score=float(sc) if np.isfinite(sc) else float('inf'), noise=p); models_[p] = kmod
    best = min(per.values(), key=lambda r: (r['score'], r['noise']))
    if not np.isfinite(best['score']):   # every candidate of every noise level diverged: training failure within the budget
        G_.check_fence(f'training failure {m}')
        G_.atomic_write_json(failed_path(out, m), dict(method=m, build_identity_sha=G_.sha_obj(build_identity(cfg, m)), diverged=diverged,
                                                       rule='every candidate of every noise level diverged (PLAN.md 7.2): no predictions; not available'))
        print('TRAINING FAILED', m, json.dumps(diverged), flush=True); return True
    kmod = models_[best['noise']]; ch = best['record']['chosen']; rel_n = kmod.n_params / ref_n
    if abs(rel_n - 1) > float(cfg.get('param_budget_rel', .25)):
        raise RuntimeError(f'{m}: {kmod.n_params} parameters = {rel_n:.3f} x the emulator structure ({ref_n}); outside the budget')
    G_.check_fence(f'net {m}')
    net = pred / f'net_{m}.pt'; G_.atomic_torch_save(net, kmod.state_dict())
    sel = dict(method=m, chosen=dict(ch, noise=best['noise']), diverged=diverged,
               per_noise={k: dict(score=v['score'], chosen=v['record']['chosen'], initial_winner=v['record']['initial_winner'],
                                  edge_flags_initial=v['record']['edge_flags_initial'], expansion=v['record']['expansion'],
                                  edge_flags_final=v['record']['edge_flags_final'], tied=v['record']['tied'],
                                  candidates=[{x: c[x] for x in ('name', 'lr', 'iters', 'val_nll', 'train_s') if x in c} for c in v['record']['candidates']],
                                  rollout_val=v['record']['rollout_val'], split=v['record']['split']) for k, v in per.items()},
               build_s=time.time() - t0)
    G_.atomic_write_json(pred / f'{m}_selection.json', sel)
    parents = {}
    for p in [float(x) for x in cfg['noise_grid']]:
        for f in sorted(noise_dir(out, m, p).glob('cand_*')):
            if not f.name.endswith('.identity.json'):
                parents[str(f.relative_to(pred))] = G_.sha256(f)
    bi = build_identity(cfg, m); chosen_rel = str(noise_dir(out, m, best['noise']).relative_to(pred) / f"{ch['name']}.pt")
    man = dict(schema=SCHEMA['net'], method=m, alias=u['alias'], family=u['arch']['family'], arch=dict(u['arch'], noise=best['noise']), centre=c0,
               n_params=kmod.n_params, n_params_emulator=ref_n, n_params_rel_emulator=rel_n, radius=kmod.radius, seed=u['seed'],
               contract_id=contract_id(C.dir), train_settings=ts, chosen=dict(ch, noise=best['noise']), net_sha256=G_.sha256(net),
               state_shapes={k: list(v.shape) for k, v in kmod.state_dict().items()}, backend=backend(cfg, u['arch']),
               build_identity=bi, build_identity_sha=G_.sha_obj(bi), parents=parents, selection_sha256=G_.sha256(pred / f'{m}_selection.json'),
               chosen_candidate=chosen_rel, state_digest=state_digest(net), host=os.uname().nodename, device=DEV, created_utc=G_.utc(),
               sees='eq-run contract coarse frames (L in train_sizes) + quench frames if train_on_quench; no microscopic spins, no L > 24, no protocol data')
    G_.atomic_write_json(pred / f'net_{m}.manifest.json', man)
    print('built', m, json.dumps(man['chosen']), 'params', kmod.n_params, f'({rel_n:.3f} x emulator)', flush=True)
    return True


def load_net(cfg, out, m):
    bad = net_problems(cfg, out, m)
    if bad:
        raise ProvenanceError('; '.join(bad))
    pred = Path(out) / 'pred'; man = json.loads((pred / f'net_{m}.manifest.json').read_text())
    net = PM.build({k: v for k, v in man['arch'].items() if k != 'noise'}, man['arch']['noise'], man['centre'], exec_cfg(cfg)['max_sites'],
                   exec_cfg(cfg)['train_ckpt_sites'])
    if {k: list(v.shape) for k, v in net.state_dict().items()} != man['state_shapes']:
        raise ProvenanceError(f'{m}: architecture differs from the manifest')
    net.load_state_dict(torch.load(pred / f'net_{m}.pt', map_location=DEV)); net.eval()
    return net, man


# ------------------------------------------------------------------------------------------------ rollouts
def roll_identity(cfg, out, m, p, L):
    _, ev = protocols(cfg); pred = Path(out) / 'pred'; man = json.loads((pred / f'net_{m}.manifest.json').read_text())
    return dict(schema=SCHEMA['roll'], method=m, net_sha256=man['net_sha256'], net_manifest_sha256=G_.sha256(pred / f'net_{m}.manifest.json'),
                contract_id=man['contract_id'], protocol=p, L=int(L), chains=int(ev['chains']), burn=burn_of(p, ev),
                rng=['protocol', m, p['name'], int(L)], eval_override=bool(cfg.get('eval_override')), code=code_sha(ROLL_CODE),
                backend=backend(cfg, man['arch']))


def roll_path(out, m, p, L):
    return Path(out) / 'pred' / f"{m}_{p['name']}_L{L}.npz"


def roll_problems(cfg, out, m, p, L):
    bad = net_problems(cfg, out, m)
    if bad:
        return bad
    ok, why = G_.check_output(roll_path(out, m, p, L), roll_identity(cfg, out, m, p, L))
    return [] if ok else [f"{m}_{p['name']}_L{L}: {why}"]


def stage_roll(cfg, out, m, pname, L, check=False):
    ps, ev = protocols(cfg); p = next((x for x in ps if x['name'] == pname), None)
    if p is None or int(L) not in [int(x) for x in sizes_of(p, ev)]:
        raise ValueError(f'unknown protocol / size {pname} L{L}')
    if check:
        return training_failed(cfg, out, m) or not roll_problems(cfg, out, m, p, L)
    refuse_after_lock(out, 'roll'); check_device(cfg)
    if training_failed(cfg, out, m):
        print(f'{m}: training failed (recorded): no rollout', flush=True); return True
    net, man = load_net(cfg, out, m); f = roll_path(out, m, p, L); ident = roll_identity(cfg, out, m, p, L); job = f'roll:{m}:{pname}:L{L}'; wk = work(out)
    if G_.ensure_or_invalidate(f, ident, wk):
        print(job, 'complete (sidecar verified), skipped', flush=True); return True
    # the checkpoint identity also names the card (BJP_CARD): a checkpoint written on another card is invalidated by Ckpt.load
    ck = G_.Ckpt(wk / 'ckpt' / (f.name + '.ckpt'), dict(ident, card=os.environ.get('BJP_CARD')), wk, exec_cfg(cfg)['ckpt_every_s'], None, job); t0 = time.time()
    r = R.run_protocol('emu', net, int(L), p, int(ev['chains']), burn_of(p, ev), m, ckpt=ck, job=job)
    bad = [k for k, v in r.items() if np.issubdtype(np.asarray(v).dtype, np.floating) and not np.isfinite(np.asarray(v)).all()]
    if bad:
        set_aside(out, [ck.path], f'{job}: non-finite arrays {bad}')
        raise NonFinite(f'{job}: non-finite arrays {bad}')
    G_.write_output(f, {k: np.asarray(v) for k, v in r.items()}, ident,
                    extra=dict(wall_s=time.time() - t0, checkpoint_saves=ck.saves, device=DEV, torch=torch.__version__, card=os.environ.get('BJP_CARD')), job=job)
    ck.done(); print(job, f'{time.time() - t0:.0f}s', flush=True)
    return True


# ------------------------------------------------------------------------------------------------ lock
def expected(cfg):
    ps, ev = protocols(cfg); r = ['pred/external_state.json']
    for m in units(cfg):
        if (Path(cfg.get('_out', '')) / 'pred' / f'{m}_TRAINING_FAILED.json').exists():
            r += [f'pred/{m}_TRAINING_FAILED.json']; continue
        r += [f'pred/net_{m}.pt', f'pred/net_{m}.manifest.json', f'pred/{m}_selection.json']
        for p in ps:
            for L in sizes_of(p, ev):
                r += [f"pred/{m}_{p['name']}_L{L}.npz", f"pred/{m}_{p['name']}_L{L}.npz.sidecar.json"]
    return r


def provenance_problems(cfg, out):
    ps, ev = protocols(cfg); bad = []
    stray = [str(q) for q in (Path(out) / 'pred').rglob('*') if q.name.startswith('.') or q.name.endswith(('.tmp', '.ckpt'))]
    if stray:
        bad.append(f'temporary files under pred/: {stray[:3]}')
    for m in units(cfg):
        if failed_path(out, m).exists():
            bad += [] if training_failed(cfg, out, m) else [f'{m}: training-failure record does not match the current build identity']
            continue
        nb = net_problems(cfg, out, m); bad += nb
        if nb:
            continue
        for p in ps:
            for L in sizes_of(p, ev):
                bad += roll_problems(cfg, out, m, p, L)
    return bad


def external_state(cfg):
    """Existence-level record of the external runs at our lock (no reference value is read)."""
    eq, pr = ref_dirs(cfg); t = pr / 'truth'
    return dict(eq_run=str(eq), proto_run=str(pr), proto_lock_sha256=G_.sha256(pr / 'LOCK.json') if (pr / 'LOCK.json').exists() else None,
                proto_truth_files=len(list(t.glob('*'))) if t.exists() else 0, proto_score_exists=(pr / 'score.json').exists(),
                lock_relation='post_truth' if t.exists() and any(t.iterdir()) else 'pre_truth', recorded_utc=G_.utc(),
                guard='production stages ran under bjplib.truthguard (reference files, external result files and pred/** of the external runs not openable)')


def our_integrity(out):
    out = Path(out); v = lock.verify(out / 'LOCK.json', out); bad = {k: v[k] for k in lock.PREFLIGHT_KEYS if v[k]}
    return dict(ok=not bad, problems=bad, lock_sha256=v['lock_sha256'], created_utc=v['created_utc'])


def stage_lock(cfg, out, cfg_path, check=False):
    out = Path(out)
    if (out / 'LOCK.json').exists():
        ours = our_integrity(out)
        if check:
            return ours['ok']
        if not ours['ok']:
            raise RuntimeError(f'existing lock does not verify: {ours["problems"]}')
        print('already locked', ours['lock_sha256'], flush=True); return True
    if check:
        return False
    bad = provenance_problems(cfg, out)
    if bad:
        raise ProvenanceError(f'refusing to lock: {len(bad)} provenance problems, e.g. {bad[:6]}')
    G_.check_fence('lock')
    eq, pr = ref_dirs(cfg)
    G_.atomic_write_json(out / 'pred' / 'external_state.json', external_state(cfg))
    code = sorted({str(q) for q in OUR_CODE + TRAIN_CODE + ROLL_CODE + SCORER_CODE} | {str(eq / 'contract' / 'contract.json'), str(eq / 'cfg_effective.json'),
                                                                                    str(pr / 'cfg_effective.json')})
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], code, cfg_path, ['truth/**'],
                         note=f"G1 backbone_j2_potts, Potts task ({cfg.get('lock_note', '')})", task_ledger=rpath(cfg['ledger']),
                         artifact_dirs=[eq / 'contract'], required=expected(dict(cfg, _out=str(out))))
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)
    return True


# ------------------------------------------------------------------------------------------------ score
def primaries(cfg, pc):
    """Primary specs: the external run's own primary first (re-bootstrap with the enlarged method set), then per family
    alias '<alias>_vs_<classical>' (unit distribution over the seeds) and per unit '<unit>_vs_<paired emulator unit>'."""
    pr = pc['primary']; us = units(cfg); out = [('frozen', pr, pc.get('replication_methods'))]; s1 = min(int(j) for j in cfg['model_seeds'])
    cl = pr['pair'][1]
    for a in sorted(cfg['families']):
        mine = [m for m, u in us.items() if u['alias'] == a]
        out.append((f'{a}_vs_{cl}', dict(pr, pair=[f'{a}_s{s1}', cl]), mine))
        for m in mine:
            e = cfg['reference']['emu_of_seed'][str(us[m]['seed'])]
            out.append((f'{m}_vs_{e}', dict(pr, pair=[m, e]), None))
    return out


def binding_now(cfg, out):
    out = Path(out); eq, pr = ref_dirs(cfg)
    ours = our_integrity(out) if (out / 'LOCK.json').exists() else dict(ok=False, lock_sha256=None)
    if (pr / 'LOCK.json').exists():
        v = lock.verify(pr / 'LOCK.json', pr); tm = lock.verify_truth_manifest(pr, v['lock_sha256'])
    else:
        v, tm = dict(ok=False, lock_sha256=None), dict(ok=False)
    return dict(our_lock_sha=ours['lock_sha256'], our_lock_ok=bool(ours['ok']), ext_lock_sha=v['lock_sha256'], ext_lock_ok=bool(v['ok']),
                ext_truth_manifest_sha=tm.get('manifest_sha256'), ext_truth_ok=bool(tm['ok']),
                ext_score_sha=G_.sha256(pr / 'score.json') if (pr / 'score.json').exists() else None, scorer_sha=G_.sha_obj(code_sha(SCORER_CODE)),
                cfg_sha=G_.sha256(out / 'cfg_effective.json'), units=list(units(cfg)), reference=dict(eq_run=str(eq), proto_run=str(pr)))


def score_problems(cfg, out):
    p = Path(out) / 'score.json'
    try:
        sc = json.loads(p.read_text())
    except (OSError, ValueError):
        return ['score file missing or unreadable']
    if sc.get('schema') != SCHEMA['score']:
        return ['score schema']
    b0 = sc.get('binding') or {}; b1 = binding_now(cfg, out)
    bad = [f'binding {k} changed' for k in b1 if b0.get(k) != b1[k]]
    if not b1['our_lock_ok']:
        bad.append('our lock does not verify now')
    return bad


def stage_score(cfg, out, check=False):
    """proto.errors and proto.cycles_report unchanged, same loop as potts_proto.stage_score, with our units added to the
    kernel set. Every primary of the periodic protocol sees IDENTICAL resamples (the RNG state is copied)."""
    out = Path(out)
    if check:
        return not score_problems(cfg, out)
    eq, pr = ref_dirs(cfg); pc = ext_cfg(pr); notes = []
    ours = our_integrity(out)
    if not ours['ok']:
        raise RuntimeError(f'our lock does not verify: {ours["problems"]}')
    v = lock.verify(pr / 'LOCK.json', pr); tmf = lock.verify_truth_manifest(pr, v['lock_sha256'])
    if not (v['ok'] and tmf['ok']):
        if not cfg.get('allow_external_integrity_failure'):
            raise RuntimeError(f'external protocol run {pr}: lock / truth manifest do not verify')
        notes.append('SMOKE: external lock / truth manifest failed and was ignored (allow_external_integrity_failure)')
    if cfg.get('protocols') or cfg.get('eval_override'):
        notes.append('protocol subset / eval override in use')
    Pe = lock.Locked(pr / 'LOCK.json', pr); Po = lock.Locked(out / 'LOCK.json', out); tr = pr / 'truth'
    nb = int(cfg.get('nboot', pc.get('nboot', 200))); rs = np.random.RandomState(20261017); ps, ev = protocols(cfg)
    failed = sorted(m for m in units(cfg) if Po.rec['predictions'].get(f'pred/{m}_TRAINING_FAILED.json'))
    ms = [m for m in units(cfg) if m not in failed]   # failed units: no predictions; 'not available' in every primary / count
    Tc = Pe.json('pred/classical_info.json')['gpfss']['Tc']
    res = dict(schema=SCHEMA['score'], protocols={}, primaries={}, notes=notes, training_failed=None, our_lock=ours, external_lock=dict(ok=bool(v['ok']), sha=v['lock_sha256']),
               external_truth_manifest=tmf, external_state_at_our_lock=Po.json('pred/external_state.json'), Tc_split=Tc)
    for p in ps:
        for L in sizes_of(p, ev):
            key = f"{p['name']}_L{L}"; t = dict(np.load(tr / f'truth_{key}.npz')); T = t['T']; B = t['m'].shape[1]
            K = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in pc['kernels']}; K.update({m: Po.npz(f'pred/{m}_{key}.npz') for m in ms})
            Q = {n: Pe.npz(f'pred/{n}_{key}.npz') for n in ('relax', 'fss_t')}

            def errs(ti, ki):
                m2t, ect = (t['m'][:, ti] ** 2).mean(1), t['ec'][:, ti].mean(1)
                r = {n: PR.errors(p, T, (k['m'][:, ki[n]] ** 2).mean(1), k['ec'][:, ki[n]].mean(1), m2t, ect, Tc) for n, k in K.items()}
                r.update({n: PR.errors(p, T, q['m2'], q['ec'], m2t, ect, Tc) for n, q in Q.items()}); return r
            point = errs(np.arange(B), {n: np.arange(k['m'].shape[1]) for n, k in K.items()})
            boots = [errs(strat_resample(rs, B), {n: strat_resample(rs, k['m'].shape[1]) for n, k in K.items()}) for _ in range(nb)]
            summ = {m: {k_: dict(point=_f(x), se=_f(np.nanstd([b[m][k_] for b in boots], ddof=1))) for k_, x in r.items()} for m, r in point.items()}
            fl = []
            for _ in range(100):
                a, b = strat_halves(rs, B)
                fl.append(PR.errors(p, T, (t['m'][:, a] ** 2).mean(1), t['ec'][:, a].mean(1), (t['m'][:, b] ** 2).mean(1), t['ec'][:, b].mean(1), Tc))
            floor = {k_: dict(half_split=_f(np.nanmean([f[k_] for f in fl])), rollout=_f(np.nanmean([f[k_] for f in fl]) / np.sqrt(2)),
                              point=_f(np.nanmean([f[k_] for f in fl]) / 2)) for k_ in fl[0]}
            entry = dict(protocol=p, L=L, summary=summ, noise_floor=floor)
            if p['kind'] == 'periodic':
                epr = pc.get('primary') or {}; is_pr = epr.get('protocol') == p['name'] and epr.get('L') == L
                st0 = copy.deepcopy(rs); first = None; pilot = dict(np.load(tr / f'pilot_{key}.npz'))
                for name, spec, rep in (primaries(cfg, pc) if is_pr else [('none', None, None)]):
                    r_ = copy.deepcopy(st0)
                    cr = PR.cycles_report(p, t, pilot, K, Q, r_, nb, pc.get('periodic'), spec, replication=rep)
                    if first is None:
                        first = (cr, r_)
                    if spec is not None:
                        res['primaries'][name] = dict(primary=cr.get('primary'), distribution=cr.get('primary_distribution'))
                entry['cycles'] = {k_: v_ for k_, v_ in first[0].items() if k_ not in ('primary', 'primary_distribution')}; rs = first[1]
            res['protocols'][key] = entry
    fz = pr / 'score.json'; diffs = []; extra_ok = True; reason = None
    if fz.exists():
        fr = json.loads(fz.read_text())
        for key, e in res['protocols'].items():
            for n in list(pc['kernels']) + ['relax', 'fss_t']:
                for k_, vv in fr['protocols'].get(key, {}).get('summary', {}).get(n, {}).items():
                    if vv.get('point') is not None and e['summary'][n][k_]['point'] is not None:
                        diffs.append(abs(vv['point'] - e['summary'][n][k_]['point']))
        fp = fr.get('primary_result') or {}; rp = (res['primaries'].get('frozen') or {}).get('primary') or {}
        res['frozen_official'] = dict(source=str(fz), sha256=G_.sha256(fz), primary_result=fp,
                                      note='official result of the external run (its own scorer and method set); never replaced by the re-bootstrap')
        res['rebootstrap_frozen_pair'] = dict(primary=rp, note='same pair re-scored with the enlarged method set (other resample stream); diagnostic only')
        if fp.get('point') is not None and rp.get('point') is not None:
            pd_ = abs(fp['point'] - rp['point']); extra_ok = pd_ <= FROZEN_TOL; reason = None if extra_ok else f'external primary point differs by {pd_}'
        elif (fp.get('point') is None) != (rp.get('point') is None):
            notes.append('availability of the external primary differs between the official result and the re-bootstrap (both reported)')
    mx = max(diffs) if diffs else None; passed = bool(diffs) and mx <= FROZEN_TOL and extra_ok
    res['frozen_point_reproduction'] = dict(n=len(diffs), max_abs_diff=mx, tol=FROZEN_TOL, passed=passed,
                                            reason=reason or ('ok' if passed else ('external score.json missing' if not fz.exists() else
                                                                                   'no external values compared' if not diffs else f'max diff {mx} > tol')))
    res['training_failed'] = failed
    res['unit_identities'] = {r: json.loads(G_.sidecar_of(out / r).read_text())['identity_sha'] for r in sorted(Po.rec['predictions']) if r.endswith('.npz')}
    res['binding'] = binding_now(cfg, out)
    G_.check_fence('score')
    G_.atomic_write_text(out / 'score.json', json.dumps(res, indent=1, default=_f))
    print('scored', notes, res['frozen_point_reproduction'], flush=True)
    return True


# ------------------------------------------------------------------------------------------------ plan / main
def mem_of(cfg, kind, arch):
    """Planned peak GPU memory (GiB) of a job, cfg mem_GiB[<kind>_<family>] (PLAN.md section 9.1); None = unknown."""
    return (cfg.get('mem_GiB') or {}).get(f"{kind}_{arch['family']}")


def plan_jobs(cfg, cfg_path, out):
    """Jobs for bjplib.jq: select per candidate, build per unit, roll per (unit, protocol, L), lock, score. Commands are
    relative to the repository root ('{PY}' = the worker's interpreter; bjplib.jq)."""
    ts = train_settings(cfg); s = ts['selection']; ps, ev = protocols(cfg); J = []; on_gpu = exec_cfg(cfg)['device'] == 'cuda'
    base = ['{PY}', '-B', bjplib.rel(HERE / 'pbb.py')]; common = ['--cfg', bjplib.rel(cfg_path), '--out', bjplib.rel(out)]

    est = cfg.get('est_s') or {}; rout = bjplib.rel(out)

    def add(jid, args, deps, kind, gpu=True, mem=None, e=None, progress='wall', globs=None):
        a = base + [args[0]] + common + args[1:]
        J.append(dict(id=jid, kind=kind, argv=a, check=a + ['--check'], deps=deps, gpu=bool(gpu and on_gpu), mem_GiB=mem, est_s=e, progress=progress,
                      progress_globs=globs or []))
    rolls = []
    for m in units(cfg):
        ar = units(cfg)[m]['arch']
        cids = []
        for p in cfg['noise_grid']:
            for lr in s['lr']:
                for it in s['iters']:
                    jid = f'select_{m}_n{p:g}_lr{lr:g}_it{it}'; cids.append(jid)
                    add(jid, ['select', '--method', m, '--cand', f'{lr:g},{it},{p:g}'], [], 'select', mem=mem_of(cfg, 'train', ar), e=est.get(f"select_{ar['family']}"))
        add(f'build_{m}', ['build', '--method', m], cids, 'build', mem=mem_of(cfg, 'train', ar), e=est.get(f"build_{ar['family']}"))
    for m in units(cfg):
        ar = units(cfg)[m]['arch']
        for p in ps:
            for L in sizes_of(p, ev):
                jid = f"roll_{m}_{p['name']}_L{L}"; rolls.append(jid)
                add(jid, ['roll', '--method', m, '--protocol', p['name'], '--L', str(L)], [f'build_{m}'], 'roll', mem=mem_of(cfg, 'roll', ar), progress='files',
                    globs=[f"{rout}/work/ckpt/{m}_{p['name']}_L{L}.npz.ckpt"])
    add('lock', ['lock'], rolls, 'lock', gpu=False)
    add('score', ['score'], ['lock'], 'score', gpu=False)
    return J


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['select', 'build', 'roll', 'lock', 'score', 'plan'])
    ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--method'); ap.add_argument('--cand'); ap.add_argument('--protocol'); ap.add_argument('--L', type=int)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv); out = Path(a.out).resolve()
    if a.stage == 'plan':
        cfg = json.loads(Path(a.cfg).read_text()); check_cfg(cfg)
        J = plan_jobs(cfg, Path(a.cfg).resolve(), out); print('\n'.join(f"{j['id']:44s} {j['kind']:6s} {'gpu' if j['gpu'] else 'cpu'}" for j in J))
        print(len(J), 'jobs', file=sys.stderr); return 0
    out.mkdir(parents=True, exist_ok=True)
    cfg0 = json.loads(Path(a.cfg).read_text()); check_cfg(cfg0)
    if os.environ.get('BJP_CLAIM_STATE') and not a.check:   # queue fencing: every commit point refuses once the claim is not ours
        G_.set_fence(os.environ['BJP_CLAIM_STATE'], os.environ['BJP_CLAIM_TOKEN'])
    if a.stage in PRODUCTION and not truthguard.state()['installed']:   # in-process callers (tests); the CLI installed it at import
        eq, pr = ref_dirs(cfg0)
        truthguard.install(bjplib.NEXT, ext_runs=[eq, pr], pred_closed=[eq, pr], log_dir=out, stage=f'potts:{a.stage}' + (':check' if a.check else ''))
    cfg, cfg_path = h2h.effective_cfg(a.cfg, out)
    if a.method is not None and a.method not in units(cfg):
        raise ValueError(f'unknown method {a.method}')
    t0 = time.time()
    try:
        if a.stage == 'select': r = stage_select(cfg, out, a.method, a.cand, a.check)
        elif a.stage == 'build': r = stage_build(cfg, out, a.method, a.check)
        elif a.stage == 'roll': r = stage_roll(cfg, out, a.method, a.protocol, a.L, a.check)
        elif a.stage == 'lock': r = stage_lock(cfg, out, cfg_path, a.check)
        else: r = stage_score(cfg, out, a.check)
    except NonFinite as e:
        print('NONFINITE', e, file=sys.stderr, flush=True); return EXIT_NONFINITE
    except Diverged as e:
        print('DIVERGED', e, file=sys.stderr, flush=True); return EXIT_DIVERGED
    if a.check:
        print('check', a.stage, 'done' if r else 'not done', flush=True); return 0 if r else EXIT_NOT_DONE
    key = '_'.join(str(x).replace(',', '-') for x in (a.stage, a.method, a.cand, a.protocol, a.L) if x is not None)
    G_.atomic_write_json(out / 'timing' / f'{key}.json', dict(seconds=time.time() - t0, utc=G_.utc(), device=DEV, host=os.uname().nodename))
    return 0


if __name__ == '__main__':
    sys.exit(main())
