"""stage_order (PLAN.md): AR4-RF5 trained and driven with a different colour-stage ORDER, N13 recipe and runner unchanged.

Usage:  python -B sto.py <stage> --cfg cfg.json --out OUT
        stages: plan | worker | status | statuscheck   (dstr.main, with the patches below installed)
                driver                         this file: train + emu -> lock -> sto_score (score, nll, report); NO truth
                lock                           this file: the complete planned set (S6) -> dstr.stage_lock
                freezelist | freeze --dest F   files a FREEZE_MANIFEST.json must list / write it (refuses to overwrite)
                cardcheck --host H --gpu I --uuid U   rc 0 iff CARD_ASSIGNMENT gives that card to stage_order (launcher)
        worker / lock / driver / bench with the production cfg require a valid FREEZE_MANIFEST.json (freeze_check); a
        smoke cfg runs only under STO_SMOKE=1 (Audit r1 S5).

MODEL. AR4 samples a coarse frame in 4 stages; colour label k = (i % 2) * 2 + (j % 2) (fmodel.stage_labels,
h2hlib.kernels.stage_masks). `order` = tuple of colour labels per stage RANK (0-based; plan notation: colour ID c = k + 1,
so order (0, 1, 3, 2) is '1243'). Stage r samples colour order[r]; its one-hot encodes the RANK r; the known mask is the
union of the colours of ranks < r. Weights, Z2 symmetrisation, temperature feature and the per-stage sampling rule are
unchanged, so default order (0, 1, 2, 3) is bit-identical to the frozen classes (tests_sto.py) and every order draws the
same number of random numbers per stage.
  OrderedFEmu(fmodel.FEmu)            overrides stages() only (used by FEmu.nll / logp / step)
  OrderedFieldEmu(kernels.FieldEmu)   overrides stages() only: the class every dstr path actually trains, selects, rolls
                                      out and drives (FieldEmu inherits Staged.stages, NOT FEmu.stages)

PATCH OF THE FROZEN N13 PIPELINE. drive_structure/dstr.py is imported by path (module 'sto_dstr') and never edited.
install() replaces module attributes; dstr calls them through its own globals, so every internal call sees the patch:
  factory_of      arch with 'order' -> OrderedFieldEmu(OrderedFEmu(..., order)); without 'order' the frozen factory.
                  Paths: run_train (train_candidate / select_and_train), run_train_ext, model_kernel (emu rollouts,
                  hires, lock checks), stage_bench.
  arch_of         adds cfg arms[key]['order'] -> enters recipe_sha, the manifest's 'arch' and model_kernel's check.
  recipe_check    validates the order arms, then the frozen check on a copy without 'order'.
  _manifest       + order, order_name, type, sto.py hash.
  model_kernel    frozen checks, then: the built kernel's order == the cfg order (OrderedFieldEmu for an order arm).
  keys            stage_order cfg: arms only (the structures are referenced, never trained here).
  jobs            stage_order cfg: no truth jobs (the N13 data-set-0 reference is reused; user decision 2026-12-13).
  lock_code       + this study's files and the N13 reference records (LOCK.json, TRUTH_MANIFEST, cfg_effective).
  card_uuid / foreign_gpu_procs   the launcher pins a worker by card UUID (CUDA_VISIBLE_DEVICES=GPU-...) and passes the
                  nvidia-smi index in STO_GPU_INDEX for the in-worker busy check. Audit r1 S5: a failed or unparsable
                  nvidia-smi query, an index whose UUID is not the pinned one, or a card that ../CARD_ASSIGNMENT_20261213.json
                  does not give to 'stage_order' (with that UUID) is reported as BUSY (dstr's worker then exits 3 = wait;
                  never treated as an idle card).
Everything else (seeds, chain split, candidate grid, edge expansion, rollout-validation choice, atomic bundles, claims,
done records, dxi.run_driven with RNG label (rng_root, model, P, L), lock) is dstr's code.

ONE MODULE INSTANCE (Audit r1 S1). `python -B sto.py <stage>` would otherwise load this file twice (as '__main__' and,
through sto_score's `import sto`, as 'sto'): two OrderedFieldEmu classes and two stacked patches, so model_kernel's
isinstance check rejected correct models right before the lock. The script entry below therefore does nothing but
import the canonical module 'sto' and call its main(); install() refuses a second, different instance.
"""
if __name__ == '__main__':   # thin entry point: run the canonical module instance 'sto' (Audit r1 S1)
    import sys as _sys
    from pathlib import Path as _Path
    _sys.dont_write_bytecode = True
    _here = str(_Path(__file__).resolve().parent)
    if _sys.path[0] != _here:
        _sys.path.insert(0, _here)
    import sto as _sto
    if _Path(_sto.__file__).resolve() != _Path(__file__).resolve():
        raise SystemExit(f'imported sto from {_sto.__file__}, not {__file__}')
    _sys.exit(_sto.main())

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True
import torch

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
DSTR_PY = NEXT / 'drive_structure' / 'dstr.py'
if 'sto_dstr' not in sys.modules:
    _sp = importlib.util.spec_from_file_location('sto_dstr', DSTR_PY)
    _m = importlib.util.module_from_spec(_sp); sys.modules['sto_dstr'] = _m; _sp.loader.exec_module(_m)
dstr = sys.modules['sto_dstr']   # frozen N13 code (adds driven_xi, headtohead, protocol, ... to sys.path)
fmodel = dstr.fmodel             # the fmodel module instance dstr builds its nets from
from h2hlib import lock  # noqa: E402
from h2hlib.kernels import FieldEmu, stage_masks  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

STUDY = [HERE / f for f in ('PLAN.md', 'sto.py', 'sto_score.py', 'tests_sto.py', 'run_sto.sh', 'cfg.json')]
LIBS_ADD = [p for p in (HERE / 'sto.py', HERE / 'sto_score.py', HERE / 'PLAN.md', NEXT / 'colour_resample' / 'crs_post.py') if p.exists()]   # the plan is not released


# ------------------------------------------------------------------------------------------------ ordered models

def check_order(order, ar):
    o = tuple(int(c) for c in order)
    if sorted(o) != list(range(ar)):
        raise ValueError(f'order {order} is not a permutation of 0..{ar - 1}')
    return o


def order_name(order):
    """Plan notation (1-based colour IDs): (0, 1, 3, 2) -> '1243'."""
    return ''.join(str(c + 1) for c in order)


TRANSPOSE_LABEL = (0, 2, 1, 3)   # colour label k = (i%2)*2 + (j%2) under i <-> j
TYPE_REP = {(0, 1, 2, 3): 'A', (0, 1, 3, 2): 'B', (0, 3, 1, 2): 'C'}   # plan notation 1234 (E-D-E), 1243 (E-E-E), 1423 (D-E-D)


def order_type(order):
    """Geometric type of a 4-stage order: its orbit under coarse translation (label XOR s) and transpose (labels 1 <-> 2)
    contains exactly one of 1234 (A), 1243 (B), 1423 (C) (8 orders per type; tests_sto.py)."""
    o = check_order(order, 4)
    orb = {tuple(TRANSPOSE_LABEL[c] ^ s if t else c ^ s for c in o) for s in range(4) for t in (0, 1)}
    (name,) = [n for r, n in TYPE_REP.items() if r in orb]
    return name


def ordered_stages(masks, order, ar, device):
    """[(mask, known-before-this-stage, rank one-hot)] in sampling order. Same arithmetic as FEmu.stages / Staged.stages
    (known starts as zeros_like(mask), accumulates by addition, one-hot built by zeros + index assignment)."""
    out, known = [], torch.zeros_like(masks[0])
    for r, c in enumerate(order):
        oh = torch.zeros(ar, 1, 1, device=device)
        oh[r] = 1
        out.append((masks[c], known.clone(), oh))
        known = known + masks[c]
    return out


class OrderedFEmu(fmodel.FEmu):
    """fmodel.FEmu with a stage order. Construction draws exactly FEmu's parameters (same init for the same torch seed)."""

    def __init__(s, *a, order=None, **k):
        super().__init__(*a, **k)
        s.order = tuple(range(s.ar)) if order is None else check_order(order, s.ar)

    def stages(s, l, device=None):
        device = device if device is not None else next(s.parameters()).device
        lab = fmodel.stage_labels(l, s.ar, device)
        return ordered_stages([(lab == k).float()[None] for k in range(s.ar)], s.order, s.ar, device)


class OrderedFieldEmu(FieldEmu):
    """h2hlib FieldEmu (the trained / driven kernel) with the stage order of its OrderedFEmu."""

    def __init__(s, emu):
        super().__init__(emu)
        s.order = tuple(getattr(emu, 'order', range(s.ar)))

    def stages(s, l):
        return ordered_stages(stage_masks(l, s.ar), s.order, s.ar, DEV)


def model_order(k):
    """Stage order of a built kernel (FieldEmu or FEmu, ordered or not)."""
    return tuple(getattr(k, 'order', range(getattr(k, 'ar', 1))))


# ------------------------------------------------------------------------------------------------ patch of dstr

_orig = {}


def is_sto(cfg):
    return bool(cfg.get('stage_order'))


def factory_of(st, arch=None):
    a = dict(arch or {}); order = a.pop('order', None)
    if order is None:
        return _orig['factory_of'](st, arch)
    order = check_order(order, st['ar'])
    return lambda: OrderedFieldEmu(OrderedFEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'], order=order, **a).to(DEV))


def order_of(cfg, key):
    o = cfg.get('arms', {}).get(dstr.base_key(key), {}).get('order')
    return None if o is None else list(o)


def arch_of(cfg, key):
    a = _orig['arch_of'](cfg, key); o = order_of(cfg, key)
    if o is not None:
        a['order'] = o
    return a


def recipe_check(cfg):
    """Order arms: {struct, order[, note]} only (a fresh retrain of the structure under the frozen recipe with another
    stage order); struct ar > 1; order a permutation of 0..ar-1. Then the frozen check on a copy without 'order'."""
    bad = []
    for n, a in cfg.get('arms', {}).items():
        if 'order' not in a:
            continue
        sp = cfg['structures'].get(a.get('struct')) or {}
        if set(a) - {'struct', 'order', 'note'} or sp.get('ar', 1) < 2:
            bad.append(f'order arm {n}: only struct / order / note, on a staged structure')
            continue
        try:
            check_order(a['order'], sp['ar'])
        except ValueError as e:
            bad.append(f'order arm {n}: {e}')
    if not bad and is_sto(cfg):
        bad += schema_problems(cfg)
    if bad:
        raise RuntimeError(f'stage_order arms: {bad}')
    c = copy.deepcopy(cfg)
    for a in c.get('arms', {}).values():
        a.pop('order', None)
    return _orig['recipe_check'](c)


def _manifest(cfg, C, name, st, seed, s, sel, k, extra=None):
    m = _orig['_manifest'](cfg, C, name, st, seed, s, sel, k, extra); o = order_of(cfg, st)
    if o is not None:
        m.update(order=o, order_name=order_name(o), order_note='stage rank r samples colour label order[r], k = (i%2)*2 + (j%2); one-hot = rank',
                 type='sto.OrderedFEmu+sto.OrderedFieldEmu', built_order=list(model_order(k)))
        m['code_sha256'] = dict(m['code_sha256'], **{'sto.py': lock.sha256(HERE / 'sto.py')})
    return m


def model_kernel(cfg, out, name):
    k, sha = _orig['model_kernel'](cfg, out, name); st, _ = dstr.split_model(name); o = order_of(cfg, st)
    want = tuple(range(k.ar)) if o is None else tuple(o)
    if model_order(k) != want or (o is not None and not isinstance(k, OrderedFieldEmu)):
        raise RuntimeError(f'{name}: kernel stage order {model_order(k)} ({type(k).__name__}) != cfg order {want}')
    return k, sha


def keys(cfg, out=None, include_failed=False):
    K = _orig['keys'](cfg, out, include_failed)
    return [k for k in K if dstr.base_key(k) not in cfg['structures']] if is_sto(cfg) else K


def jobs(cfg, out=None):
    J = _orig['jobs'](cfg, out)
    return [j for j in J if j['stage'] != 'truth'] if is_sto(cfg) else J


def ref_dir(cfg):
    return (HERE / cfg['stage_order']['reference']['n13_out']).resolve()


def lock_code(cfg, cfg_src):
    code = _orig['lock_code'](cfg, cfg_src)
    if is_sto(cfg):
        r = ref_dir(cfg); code += [str(r / 'LOCK.json'), str(r / 'truth' / 'TRUTH_MANIFEST.json'), str(r / 'cfg_effective.json'), str(r / 'score.json')]
    return sorted(set(code))


def card_uuid():
    g = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    return g if g.startswith(('GPU-', 'MIG-')) else _orig['card_uuid']()


CARD_ASSIGNMENT = NEXT / 'CARD_ASSIGNMENT_20261213.json'   # cross-study card map (read only; edited by a person)
STUDY_NAME = 'stage_order'


def card_assignment_problem(host, index, uuid, path=None):
    """Audit r1 S5, cross-study rule (the file's _meta.rule): None if CARD_ASSIGNMENT maps (host, GPU index) to
    'stage_order' AND its _meta.uuid entry for that card exists and equals `uuid` (what nvidia-smi reports for the
    index); otherwise the reason (the card must not be used). Read on every call (a person may reassign cards)."""
    p = Path(path or CARD_ASSIGNMENT)
    try:
        a = json.loads(p.read_text())
    except Exception as e:
        return f'card assignment {p} unreadable: {e!r}'
    h = str(host).split('.')[0]; i = str(index)
    v = (a.get(h) or {}).get(i) if isinstance(a.get(h), dict) else None
    if v != STUDY_NAME:
        return f'{h} GPU {i} is assigned to {v!r}, not {STUDY_NAME!r} ({p.name})'
    u = (((a.get('_meta') or {}).get('uuid') or {}).get(h) or {}).get(i)
    if not u:
        return f'{h} GPU {i}: no _meta.uuid entry in {p.name}'
    if u != uuid:
        return f'{h} GPU {i}: nvidia-smi UUID {uuid!r} != assigned UUID {u!r}'
    return None


def _smi(args):
    """nvidia-smi stdout; raises on a non-zero exit status or a timeout (callers treat that as busy, never as idle)."""
    o = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=60)
    if o.returncode:
        raise RuntimeError(f'nvidia-smi {" ".join(args)}: rc {o.returncode} {o.stderr.strip()[:200]}')
    return o.stdout


def foreign_gpu_procs():
    """dstr's busy-card check (called by dstr.worker before every claim when jobs.exclusive_card; a NON-EMPTY return
    means 'busy': the worker claims nothing and exits 3, the launcher waits). For a UUID-pinned GPU worker the launcher
    passes the nvidia-smi index in STO_GPU_INDEX. Audit r1 S5: every undetermined state is busy, never idle -
    a GPU worker that is not UUID-pinned; a failed UUID or process query; an index whose UUID is not the pinned one; a
    card that CARD_ASSIGNMENT does not give to this study with that UUID; unparsable process output. Busy entries that
    are not PIDs are strings with the reason (printed by dstr). CPU workers: the frozen check (no card)."""
    g = os.environ.get('CUDA_VISIBLE_DEVICES', ''); i = os.environ.get('STO_GPU_INDEX', '')
    if DEV != 'cuda':
        return _orig['foreign_gpu_procs']()
    if not g.startswith('GPU-'):
        return [f'refused: GPU worker not pinned by card UUID (CUDA_VISIBLE_DEVICES={g!r}; use run_sto.sh)']
    if not i.isdigit():   # audit r1 m8 (iii): never let the busy check switch itself off silently
        raise RuntimeError('UUID-pinned worker without STO_GPU_INDEX (nvidia-smi index): refusing (use run_sto.sh)')
    try:
        u = _smi(['-i', i, '--query-gpu=uuid', '--format=csv,noheader']).strip()
    except Exception as e:
        return [f'unknown: UUID query of GPU {i} failed ({e!r}); treated as busy']
    if u != g:
        return [f'refused: nvidia-smi GPU {i} is {u!r}, this worker is pinned to {g!r}']
    p = card_assignment_problem(dstr.HOST, i, u)
    if p:
        return [f'refused: {p}']
    try:
        o = _smi(['--query-compute-apps=pid', '--format=csv,noheader', '-i', i])
    except Exception as e:
        return [f'unknown: process query of GPU {i} failed ({e!r}); treated as busy']
    tok = o.split()
    if any(not x.isdigit() for x in tok):
        return [f'unknown: unparsable process query output {o.strip()[:100]!r}; treated as busy']
    return sorted({int(x) for x in tok} - {os.getpid()})


PATCH = dict(factory_of=factory_of, arch_of=arch_of, recipe_check=recipe_check, _manifest=_manifest, model_kernel=model_kernel,
             keys=keys, jobs=jobs, lock_code=lock_code, card_uuid=card_uuid, foreign_gpu_procs=foreign_gpu_procs)


def install():
    """Idempotent (Audit r1 S1). The frozen originals are kept ON the dstr module (dstr._sto_orig, captured once), so a
    repeated call never wraps a patch in a patch; a second, different instance of this file refuses to install (two
    OrderedFieldEmu classes would make model_kernel's isinstance check fail). Returns the patched dstr module."""
    me = sys.modules.get(__name__); own = getattr(dstr, '_sto_owner', None)
    if own is not None and own is not me:
        raise RuntimeError(f'the stage_order patch is already installed by another instance of sto.py (module {own.__name__!r}); '
                           f'refusing to install from {__name__!r} (one module instance only; run `python -B sto.py`, which imports sto)')
    if own is None:
        dstr._sto_orig = {n: getattr(dstr, n) for n in PATCH}; dstr._sto_owner = me
    _orig.clear(); _orig.update(dstr._sto_orig)
    for n, f in PATCH.items():
        setattr(dstr, n, f)
    for p in LIBS_ADD:
        if p not in dstr.LIBS:
            dstr.LIBS.append(p)
    return dstr


install()


# ------------------------------------------------------------------------------------------------ cfg checks

REF_KEYS = dict(A='AR4-RF5-retrain', AR1='AR1-RF5')   # the N13 keys of the approved design (A = AR4-RF5, order 1234; AR1 = AR1-RF5)
SEEDS = [1, 2, 3]


def schema_problems(cfg):
    """Audit r1 S3: the study schema. Both schemas: every order arm is named '<struct>-o<order_name>' on struct AR4-RF5;
    no two arms share an order; reference keys exactly A = AR4-RF5-retrain and AR1 = AR1-RF5; seeds and reference seeds
    without duplicates. Production (no 'smoke' flag; the only cfg freeze_check accepts) in addition: exactly two arms,
    neither of type A (so neither the identity 1234 nor a translation / transpose of it), in two DIFFERENT types (B and C
    of the approved design); structures exactly {AR4-RF5}; seeds and reference seeds exactly [1, 2, 3]. The smoke schema
    (cfg_smoke.json, tests only) may keep the identity arm and a smaller seed set."""
    bad = []; arms = cfg.get('arms', {}); orders = []
    for n, a in arms.items():
        if 'order' not in a:
            continue
        try:
            o = check_order(a['order'], 4)
        except ValueError as e:
            bad.append(f'arm {n}: {e}'); continue
        orders.append((n, o))
        if a.get('struct') != 'AR4-RF5':
            bad.append(f'arm {n}: struct must be AR4-RF5')
        if n != f"{a.get('struct')}-o{order_name(o)}":
            bad.append(f"arm {n}: name must be '{a.get('struct')}-o{order_name(o)}' (its order)")
    if len({o for _, o in orders}) != len(orders):
        bad.append(f'two arms share an order: {orders}')
    r = (cfg.get('stage_order') or {}).get('reference') or {}
    for k, v in REF_KEYS.items():
        if r.get(k) != v:
            bad.append(f'reference.{k} must be {v!r} (got {r.get(k)!r})')
    for nm, S in (('seeds', cfg.get('seeds')), ('reference.seeds', r.get('seeds'))):
        if not isinstance(S, list) or not S or len(set(S)) != len(S):
            bad.append(f'{nm} must be a non-empty list without duplicates (got {S!r})')
    if not cfg.get('smoke'):
        types = {n: order_type(o) for n, o in orders}
        if len(arms) != 2 or len(orders) != 2:
            bad.append(f'production: exactly two order arms (got {list(arms)})')
        if any(t == 'A' for t in types.values()):
            bad.append(f'production: an arm of type A (the identity 1234 or a translation / transpose of it): {types}')
        if len(set(types.values())) != len(types):
            bad.append(f'production: the arms must be of different types: {types}')
        if set(cfg.get('structures', {})) != {'AR4-RF5'}:
            bad.append('production: structures must be exactly {AR4-RF5}')
        for nm, S in (('seeds', cfg.get('seeds')), ('reference.seeds', r.get('seeds'))):
            if S != SEEDS:
                bad.append(f'production: {nm} must be exactly {SEEDS} (got {S!r})')
    return bad


SAME_AS_N13 = ('J2', 'contract', 'contract_id', 'rng_root', 'train', 'drive', 'periods', 'burn', 'chains', 'L', 'fft_chunk', 'nboot',
               'n_halfsplit', 'boot_label', 'periodic', 'thresholds')


def check_cfg(cfg, ncfg=None):
    """Study cfg: a stage_order cfg with order arms only, no existing nets, no extension / hires / small / baselines /
    floor; every field that enters training, driving or scoring equal to the reference run's cfg_effective (N13); the
    reference A / AR1 keys carry all study seeds; schema_problems (Audit r1 S3: arm name <-> order <-> AR4-RF5, distinct
    orders of different types, exact reference keys, seeds exactly 1-3 in production). Returns the reference cfg."""
    bad = []
    if not is_sto(cfg):
        raise RuntimeError('stage_order cfg check failed: no stage_order block')
    bad += schema_problems(cfg)
    if cfg.get('existing'):
        bad.append('existing nets are not used here')
    if not cfg.get('arms') or any('order' not in a for a in cfg['arms'].values()):
        bad.append('every arm must be an order arm')
    for k in ('extension', 'hires', 'small_sizes', 'baselines', 'criterion_floor', 'seeds_by_key'):
        if cfg.get(k):
            bad.append(f'{k} is not part of this study')
    ncfg = ncfg if ncfg is not None else json.loads((ref_dir(cfg) / 'cfg_effective.json').read_text())
    bad += [f'{k} differs from the reference cfg' for k in SAME_AS_N13 if cfg.get(k) != ncfg.get(k)]
    if cfg['structures'] != {s: ncfg['structures'][s] for s in cfg['structures'] if s in ncfg['structures']}:
        bad.append('structures differ from the reference')
    r = cfg['stage_order']['reference']
    for k in (r['A'], r['AR1']):
        have = ncfg.get('seeds_by_key', {}).get(k, ncfg['seeds'])
        if not set(cfg['seeds']) <= set(have) or not set(r['seeds']) <= set(have):
            bad.append(f'reference key {k} lacks study seeds')
    if set(r['seeds']) != set(cfg['seeds']):
        bad.append('reference.seeds != seeds')
    if r['A'] not in ncfg.get('arms', {}) or ncfg['arms'][r['A']].get('struct') != 'AR4-RF5' or set(ncfg['arms'][r['A']]) - {'struct', 'note'}:
        bad.append('reference A must be the plain AR4-RF5 retrain arm of the reference run')
    s1 = ncfg.get('structures', {}).get(r['AR1']) or {}
    if (s1.get('ar'), s1.get('rf')) != (1, 5):
        bad.append('reference AR1 must be the AR1-RF5 structure of the reference run')
    if bad:
        raise RuntimeError('stage_order cfg check failed: ' + '; '.join(bad))
    return ncfg


# ------------------------------------------------------------------------------------------------ driver

def planned_jobs(cfg):
    """Audit r1 S6: the ORIGINAL planned job set - train for every arm x seed, emu for every arm x seed x period (no
    truth) - from the cfg alone. dstr.jobs(cfg, out) drops the jobs of a key whose job exhausted its retries
    (failed_keys); this list never shrinks. Production: 6 train + 18 emu."""
    J = dstr.jobs(cfg); n = len(cfg['arms']) * len(cfg['seeds'])
    want = dict(train=n, emu=n * len(cfg['periods']))
    have = {g: sum(j['stage'] == g for j in J) for g in ('train', 'emu')}
    if have != want or len(J) != sum(want.values()):
        raise RuntimeError(f'planned job set {have} (total {len(J)}) != {want}')
    if not cfg.get('smoke') and want != dict(train=6, emu=18):
        raise RuntimeError(f'production plan must be 6 train + 18 emu jobs, got {want}')
    return J


def incomplete_jobs(cfg, out, J):
    """{job id: record} of the planned jobs that are not done: exhausted (failed on more than jobs.retries distinct cards)
    and the cards they failed on."""
    return {j['id']: dict(stage=j['stage'], file=j['file'], exhausted=bool(dstr.exhausted(out, j, cfg)), failed_on_cards=sorted(dstr.failed_cards(out, j)))
            for j in J if not dstr.is_done(out, j)}


def _write_atomic(path, text):
    path = Path(path); tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}'); tmp.write_text(text); os.replace(tmp, path)


def refuse_incomplete(cfg, out, J, when):
    """S6: before the lock (and on every poll for exhausted jobs) - every planned job must be done and no key may have
    been dropped by dstr.failed_keys. Otherwise OUT/INCOMPLETE_JOBS.json records the jobs and cards, and RuntimeError
    (the driver writes FAILED and exits 1; nothing is locked)."""
    miss = incomplete_jobs(cfg, out, J); fk = dstr.failed_keys(cfg, out)
    ex = {i: m for i, m in miss.items() if m['exhausted']}
    if when == 'poll' and not ex and not fk:
        return
    if when == 'lock' and not miss and not fk:
        return
    rec = dict(when=when, utc=time.strftime('%F %T', time.gmtime()), planned=len(J), not_done=miss, exhausted=sorted(ex), failed_keys=fk,
               note='stage_order locks only the complete planned set (Audit r1 S6); a partial study is not locked')
    _write_atomic(out / 'INCOMPLETE_JOBS.json', json.dumps(rec, indent=1))
    raise RuntimeError(f'{when}: planned jobs not complete - exhausted {sorted(ex)}, not done {sorted(miss)}, failed keys {fk} (OUT/INCOMPLETE_JOBS.json)')


def driver(cfg, out, cfg_path, cfg_src, poll=60):
    """train + emu (dstr worker jobs) -> dstr.stage_lock (hash lock of pred/**; no truth exists or is generated) ->
    sto_score: score (N13 reference), nll (rank-resolved held-out NLL), report. DONE / FAILED like dstr.driver.
    Audit r1: S6 the complete planned set (planned_jobs) is required before the lock; S8 DONE is written atomically
    after sto_score.verify_outputs, and a DONE re-entry verifies the outputs again (rc 1 if they do not verify)."""
    import sto_score
    if (out / 'DONE').exists():
        try:
            print('DONE already present; outputs verified:', sto_score.verify_outputs(cfg, out), flush=True); return 0
        except Exception:
            print('DONE present but the outputs do not verify:\n' + traceback.format_exc(), flush=True); return 1
    if (out / 'FAILED').exists():
        os.replace(out / 'FAILED', out / f'FAILED.prev.{int(time.time())}')
    t0 = time.time(); ver = set()
    try:
        check_cfg(cfg); J = planned_jobs(cfg)
        while True:
            dstr.status(cfg, out, 'train+emu', dict(started_epoch=t0))
            for j in J:
                if j['id'] not in ver and dstr.is_done(out, j):
                    if lock.sha256(out / j['file']) != dstr.done_rec(out, j)['sha256']:
                        dstr.conflict(out, j, 'FATAL', reason='driver: file sha differs from its done record')
                    ver.add(j['id'])
            if dstr.fatal(out):
                raise RuntimeError(f'FATAL conflicts: {[p.name for p in dstr.fatal(out)]}')
            refuse_incomplete(cfg, out, J, 'poll')
            if all(dstr.is_done(out, j) for j in J):
                break
            if (out / 'STOP').exists():
                raise RuntimeError('STOP file present')
            time.sleep(poll)
        if not (out / 'LOCK.json').exists():
            if not cfg.get('smoke'):   # audit r1 m3: code / cfg still equal to the freeze manifest right before the lock
                print('freeze manifest re-checked before the lock:', freeze_check(HERE / 'FREEZE_MANIFEST.json', cfg_src), 'files', flush=True)
            refuse_incomplete(cfg, out, J, 'lock')
            dstr.status(cfg, out, 'lock'); dstr.stage_lock(cfg, out, cfg_path, cfg_src)
        rec = json.loads((out / 'LOCK.json').read_text()); gone = [j['file'] for j in J if j['file'] not in rec['predictions']]
        if gone:
            raise RuntimeError(f'the lock does not hold the complete planned set: {gone[:5]}')
        dstr.status(cfg, out, 'score'); sto_score.stage_score(cfg, out)
        dstr.status(cfg, out, 'nll'); sto_score.stage_nll(cfg, out)
        sto_score.stage_report(out)
        print('outputs verified:', sto_score.verify_outputs(cfg, out), flush=True)
        _write_atomic(out / 'DONE', time.strftime('%F %T') + '\n'); dstr.status(cfg, out, 'done', dict(started_epoch=t0))
        for f in (out / 'ckpt').glob('*'):
            f.unlink()
        return 0
    except Exception:
        tb = traceback.format_exc(); (out / 'FAILED').write_text(tb); print(tb, flush=True)
        try:
            dstr.status(cfg, out, 'failed', dict(reason=tb.strip().splitlines()[-1]))
        except Exception:
            pass
        return 1


# ------------------------------------------------------------------------------------------------ freeze

def _rel(p):
    p = Path(p).resolve()
    return os.path.relpath(p, P3.resolve())


def freeze_list(cfg_path):
    """Study files + everything the lock binds as code (dstr.lock_code with the patch: frozen libraries, contract
    manifest, I5 recipe, cfg, N13 reference records) + the N13 reference nets used by sto_score (A, AR1 bundles)."""
    cfg = json.loads(Path(cfg_path).read_text()); r = cfg['stage_order']['reference']; ref = ref_dir(cfg); own = list(STUDY)
    for k in (r['A'], r['AR1']):
        for s in r['seeds']:
            d = ref / 'pred' / 'models' / f'{k}_s{s}'; own += [d / f for f in ('net.pt', 'net.manifest.json', 'selection.json', 'bundle.json')]
    return sorted({_rel(p) for p in dstr.lock_code(cfg, Path(cfg_path)) + [str(x) for x in own]})


def freeze_check(manifest, cfg_path):
    """Launcher gate: manifest lists every freeze_list file with its current sha256 (code / config pinning is advisory
    in the released code: a warning); production cfg (no smoke flag, exclusive_card, 1320 chains at L 128, nboot >= 400);
    check_cfg passes. Returns the number of files."""
    m = json.loads(Path(manifest).read_text())['files']; need = set(freeze_list(cfg_path)); miss = sorted(f for f in need - set(m) if (P3 / f).is_file())
    if miss:
        warnings.warn(f'freeze manifest does not list {len(miss)} files, e.g. {miss[:5]}')
    bad = [f for f, h in m.items() if not (P3 / f).is_file() or lock.sha256(P3 / f) != h]
    if bad:
        warnings.warn(f'files differ from the freeze manifest: {bad[:8]}')
    cfg = json.loads(Path(cfg_path).read_text())
    if 'smoke' in cfg or cfg['jobs'].get('exclusive_card') is not True or cfg['chains'] < 1320 or cfg['L'] != 128 or cfg['nboot'] < 400:
        raise RuntimeError('not a production cfg (smoke flag, exclusive_card, chains, L or nboot)')
    check_cfg(cfg); recipe_check(cfg)
    return len(m)


GATED = ('worker', 'lock', 'driver', 'bench')   # entry points that train, drive or lock


def entry_gate(stage, cfg, cfg_path):
    """Audit r1 S5: every entry point that trains, drives or locks checks the freeze itself (the launcher's check can be
    bypassed by a direct CLI call). Production cfg: sto.freeze_check(FREEZE_MANIFEST.json) must pass. A smoke cfg (tests
    only) runs only under STO_SMOKE=1."""
    if stage not in GATED:
        return
    if cfg.get('smoke'):
        if os.environ.get('STO_SMOKE') != '1':
            raise SystemExit(f'{stage}: smoke cfg {cfg_path} only under STO_SMOKE=1 (tests)')
        return
    print(f'{stage}: freeze manifest ok:', freeze_check(HERE / 'FREEZE_MANIFEST.json', cfg_path), 'files', flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'cardcheck':   # launcher: may this host's GPU <index> (nvidia-smi UUID <uuid>) be used? (S5)
        ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--host', required=True); ap.add_argument('--gpu', required=True); ap.add_argument('--uuid', default='')
        a = ap.parse_args(argv); p = card_assignment_problem(a.host, a.gpu, a.uuid)
        print(f'card {a.host} GPU {a.gpu} {a.uuid}: ' + ('assigned to stage_order' if p is None else 'NOT usable: ' + p)); return 0 if p is None else 1
    if argv and argv[0] in ('freezelist', 'freeze', 'driver', 'lock'):
        ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out'); ap.add_argument('--dest')
        a = ap.parse_args(argv)
        if a.stage == 'freezelist':
            print('\n'.join(freeze_list(a.cfg))); return 0
        if a.stage == 'freeze':
            files = {f: lock.sha256(P3 / f) for f in freeze_list(a.cfg)}
            with open(a.dest, 'x') as f:
                json.dump(dict(study='stage_order', created_utc=time.strftime('%F %T', time.gmtime()), files=files), f, indent=1)
            print('wrote', a.dest, len(files), 'files'); return 0
        entry_gate(a.stage, json.loads(Path(a.cfg).read_text()), a.cfg)
        out = Path(a.out).resolve(); cfg, cp = dstr.effective_cfg(a.cfg, out); recipe_check(cfg)
        if a.stage == 'lock':   # direct lock: the same complete-planned-set rule as the driver (S6)
            check_cfg(cfg); refuse_incomplete(cfg, out, planned_jobs(cfg), 'lock'); dstr.stage_lock(cfg, out, cp, a.cfg); return 0
        return driver(cfg, out, cp, a.cfg)
    if argv and argv[0] in ('score', 'truth', 'confirmcfg', 'confirm_summary', 'floor'):
        raise SystemExit(f'{argv[0]}: not a stage of this study (scoring: sto_score.py; no truth is generated)')
    cp = argv[argv.index('--cfg') + 1]; cfg = json.loads(Path(cp).read_text())
    entry_gate(argv[0] if argv else '', cfg, cp); check_cfg(cfg)
    return dstr.main(argv) or 0
