"""N13 drive_structure: driven-task structure control under the information contract (PLAN.md r2).

Usage:  python dstr.py <stage> --cfg cfg.json --out OUT
        stages: bench | plan | worker | driver | floor | lock | score | statuscheck | status | freezelist | freeze |
                confirmcfg --contract K [--dest FILE] | confirm_summary --outs K=DIR ...
(The first call writes OUT/cfg_effective.json; later calls must use the identical config; the lock hashes it.)

WHAT IT DOES
  train   (GPU, worker)  every key (structure or training-data arm) x model seed that is not an existing checkpoint is
                         trained on NN contract 0 with the I5 recipe of emu_s{1,2,3}: h2hlib.kernels.select_and_train
                         (same chain split, candidate grid, edge expansion, rollout-validation criterion, Adam + cosine,
                         quench fraction), only the factory differs: FieldEmu(fmodel.FEmu(hist, rf, ar)) - fmodel's
                         'depth' layout is p2.Emu's layout for rf 3/5 (same nn.Sequential, same initialisation draws;
                         tests_dstr.py) and extends it to rf 7/9 by stacking further 3x3 convs. Z2 symmetrisation and the
                         temperature feature are FieldEmu's. Seeds per key: cfg seeds / seeds_by_key.
                         -> pred/models/<key>_s<seed>/{net.pt, net.manifest.json, selection.json, sel/}
                         The three AR4-RF5 checkpoints are the I5 main-run nets (h2h.load_trained, provenance-verified).
  ext     (decision)     when all seeds of a key are trained, decide_ext records in pred/ext/<key>.json whether its
                         extension arm '<key>-ext' (one more doubling of the iteration budget) is queued: selected
                         checkpoint on 'iters_max' in >= extension.min_seeds seeds. Its models are then trained
                         (run_train_ext) and, unless the base checkpoint stands, rolled out like every other model.
  hires   (GPU, worker)  high-resolution contract-only criterion of every evaluated model's selected checkpoint (480
                         rollout chains per T against all contract chains; recorded only)   -> pred/hires_<model>.npz
  emu     (GPU, worker)  every model x period at L = 128, 1320 chains: dxi.run_driven (frozen N8 runner, records m, ec,
                         S10..S40, s0, s1, Sk, SkA) for hist-1 kernels; run_driven_h (this file) for hist > 1, which is
                         run_driven with the full history carried across segments and checkpoints (bitwise equal to
                         dxi.run_driven(segmented=False); tests_dstr.py)       -> pred/<model>_P<P>_L128.npz
  small   (GPU, worker)  microscopic runs of the same drives at L = 8, 16, 24 (inputs of the small-system baselines)
  floor   (CPU, driver)  contract-only noise floor of the selection criterion        -> pred/criterion_floor.json
  lock    (CPU, driver)  h2hlib.lock.create over pred/** (nets, selection records and caches, extension decisions, floor,
                         hires files, baselines and rollouts) + code + cfg + PLAN.md; ONE lock group (extension arms
                         included), so every reference is generated after every prediction
  truth   (GPU, worker)  microscopic reference L = 128 per period, only after the lock; RNG role 'truth|<sha16 of LOCK>'
                                                                               -> truth/truth_P<P>_L128.npz
  score   (CPU, driver)  dxi estimators (Run, quant, errs, err_ci, stationarity, noise floor) per unit; paired bootstrap
                         (truth replicates shared, model chains resampled independently); linear structure contrasts
                         (primary D_int) per seed on the seeds all terms share, seed mean with the bootstrap interval and
                         the seed-level t interval; selection table with floor, seed SD, edge flags and hires scores;
                         criterion-vs-driven ranking; the internal numeric selection rule as flags; spatial diagnostics
                                                                 -> score.json, score.md, selection_scores.json
PUBLICATION (r2, Audit F01). A model is ONE atomic directory bundle pred/models/<key>_s<seed>/ = {net.pt, selection.json,
net.manifest.json, sel/ (candidate cache), bundle.json (all hashes)}, renamed into place once; the done marker carries
the net, selection, manifest and bundle hashes; verify_model checks that net.pt equals the selection record's chosen
candidate weights (model_kernel before every rollout, stage_lock before the lock). Cached candidates are per-attempt
bundles under OUT/work/sel/. An attempt that lost its claim publishes nothing; a bundle without a marker is adopted.
r2 ARMS / STAGES. Matched controls: arms with `arch` (fixed depth 4; width 64 or parameter-matched) separate RF from depth
and parameter count. Confirmation stage: after the contract-0 run, `confirmcfg` derives the cfg that re-trains the tied-set
candidates and the main model on contract 1 / 2 (own output directory, lock and reference); `confirm_summary` combines.
Multiplicity: `primary_family` (Holm) here, the candidate-minus-main composite (Holm) in the confirmation summary.
INFORMATION FLOW. train/ext/hires/emu/floor read only the contract, cfg and nets. Nothing but `score` opens truth/.
Checkpoint selection and the extension trigger use small-system contract data only; the internal structure rule's
acceptance / replacement steps (selection_rule, a reported analysis) use the L = 128 driven errors, i.e. the reference.
Reused code (driven_xi/dxi.py, headtohead/h2h.py + h2hlib, factorial/fmodel.py, protocol/proto.py) is imported, never
edited. Job publication, claims, heartbeats, retries on distinct cards and done markers are dxi's functions.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
sys.path.insert(0, str(NEXT / 'driven_xi'))
import dxi  # noqa: E402  (frozen N8 code; adds protocol, headtohead, inhomog, shared/scale/src to sys.path)
from dxi import (Interrupted, CardUnusable, Run, quant, errs, err_ci, ci, floor_of, multiples, noise_half, SkMeter, REC,  # noqa: E402
                 _enc, _dec, _put_json, _read_json, _link, _link_json, claim, release, beat, owns, is_done, done_rec, done_path,
                 make_done, adopt, finish, fails, failed_cards, fatal, conflict, card_id, gpu_preflight, ckpts_of, truth_tag,
                 truth_ready, truth_go, proto_of, window, xi12)
from proto import schedule, phase_curves  # noqa: E402
import h2h  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.kernels import FieldEmu, select_and_train, train_kernel, train_candidate, chain_split, rollout_val_score, _edges  # noqa: E402
from h2hlib.rollout import kernel_init_eq, eq_curve  # noqa: E402
from h2hlib.sim import DEV, TAU, coarse_energy, gen  # noqa: E402

FMODEL_PY = NEXT / 'factorial' / 'fmodel.py'
ELIG_PY = NEXT / 'driven_addons' / 'eligibility.py'
_spec_e = importlib.util.spec_from_file_location('dstr_eligibility', ELIG_PY)
eligibility = importlib.util.module_from_spec(_spec_e); _spec_e.loader.exec_module(eligibility)   # import by path (MINOR 8, r2c): the F08 eligibility logic
STEADY, FINITE = eligibility.STEADY, eligibility.FINITE
_spec = importlib.util.spec_from_file_location('dstr_fmodel', FMODEL_PY)
fmodel = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fmodel)   # import by path: no sys.path entry for factorial/
HOST = dxi.HOST
MODES = ('S10', 'S11', 'S20', 'S30', 'S40')
LIBS = [Path(dxi.__file__).resolve(), FMODEL_PY, ELIG_PY] + [Path(x) for x in dxi.LIBS]


def resolve(rel):
    p = Path(rel)
    return p if p.is_absolute() else (HERE / p).resolve()


# ------------------------------------------------------------------------------------------------ structures

def struct_of(name):
    """'AR4-RF5' -> dict(ar=4, rf=5, hist=1); 'AR4-RF5-H2' -> hist 2. H1 is omitted in names (manuscript convention)."""
    m = re.fullmatch(r'AR(\d+)-RF(\d+)(?:-H(\d+))?', name)
    if not m or m.group(3) == '1':
        raise ValueError(f'bad structure name {name!r}')
    return dict(ar=int(m.group(1)), rf=int(m.group(2)), hist=int(m.group(3) or 1))


def struct_name(ar, rf, hist):
    return f'AR{ar}-RF{rf}' + (f'-H{hist}' if hist != 1 else '')


def factory_of(st, arch=None):
    """FieldEmu around fmodel.FEmu (default: rf_mode 'depth', hidden 64): built on the CPU and moved to DEV, exactly as
    h2hlib.kernels.new_p2_emu builds p2.Emu, so torch.manual_seed(seed) before the call gives the same initial weights.
    arch (matched controls only, r2): dict(rf_mode='fixeddepth', depth, hidden) passed to fmodel.FEmu."""
    return lambda: FieldEmu(fmodel.FEmu(hist=st['hist'], rf=st['rf'], ar=st['ar'], **(arch or {})).to(DEV))


EXT = '-ext'   # suffix of an extended-iteration arm key (S5): '<key>-ext' = <key> with one more doubling of the iteration budget


def base_key(key):
    return key[:-len(EXT)] if key.endswith(EXT) else key


def keys(cfg, out=None, include_failed=False):
    """Model keys: every structure, then every training-data arm (E10: e.g. 'AR4-RF5-Ltr16' = AR4-RF5 trained on L <= 16);
    with `out`, also the extended-iteration arms '<key>-ext' that the recorded trigger decisions (pred/ext/<key>.json)
    have queued, and WITHOUT the failed keys (failed_keys; M3, r2c) unless include_failed."""
    K = list(cfg['structures']) + list(cfg.get('arms', {}))
    if out is None:
        return K
    K = K + [k + EXT for k in K if (ext_decision(out, k) or {}).get('triggered')]
    if include_failed:
        return K
    bad = set(failed_keys(cfg, out)); return [k for k in K if k not in bad and base_key(k) not in bad]


def _fail_cards(out):
    """{job id: set of cards it failed on}, from ONE listing of OUT/fail (dxi's fail records; unparsable ones ignored)."""
    o = {}
    for f in (out / 'fail').glob('*.json') if (out / 'fail').exists() else []:
        x = _read_json(f)
        if isinstance(x, dict) and x.get('card'):
            o.setdefault(f.name.rsplit('.', 2)[0], set()).add(x['card'])
    return o


def failed_keys(cfg, out):
    """M3 (r2c): a key (structure or arm) is FAILED when any of its jobs (train, hires, emu of any of its seeds) has failed
    on more than jobs.retries distinct cards without being done. A failed key is dropped from the job list, the lock, the
    contrasts, the ranking and the rule; every other key continues; it is reported (score.json failed_keys). Fixed at the
    lock in pred/FAILED_KEYS.json (locked); afterwards that file is the answer. Returns {key: [exhausted job ids]}."""
    f = out / 'pred' / 'FAILED_KEYS.json'
    if f.exists():
        return json.loads(f.read_text())['keys']
    fc = _fail_cards(out); r = cfg['jobs']['retries']; o = {}
    if not fc:
        return o
    for key in keys(cfg, out, include_failed=True):
        if key in cfg['existing']:
            ids = []
        else:
            ids = [(f'train_{key}_s{s}', f'pred/models/{key}_s{s}/net.pt') for s in seeds_of(cfg, key)]
        ids += [(f'hires_{key}_s{s}', f'pred/hires_{key}_s{s}.npz') for s in seeds_of(cfg, key)]
        ids += [(f"{key}_s{s}_P{p['P']}_L{cfg['L']}", f"pred/{key}_s{s}_P{p['P']}_L{cfg['L']}.npz") for s in seeds_of(cfg, key) for p in cfg['periods']]
        bad = [i for i, fl in ids if len(fc.get(i, ())) > r and not is_done(out, dict(id=i, file=fl))]
        if bad:
            o[key] = bad
    return o


def struct_key(cfg, key):
    key = base_key(key)
    return cfg['arms'][key]['struct'] if key in cfg.get('arms', {}) else key


def seeds_of(cfg, key):
    """Model seeds of a key: cfg seeds_by_key (S6: 6 seeds for the AR4 structures with RF >= 5), else cfg seeds; an
    existing (reused) structure has exactly the seeds of its nets; an extension arm has its base key's seeds."""
    key = base_key(key)
    if key in cfg['existing']:
        return sorted(int(k) for k in cfg['existing'][key]['nets'])
    return list(cfg.get('seeds_by_key', {}).get(key, cfg['seeds']))


def spec(cfg, key):
    """(ar, rf, hist) of a model key."""
    return cfg['structures'][struct_key(cfg, key)]


def train_sizes_of(cfg, key):
    return cfg.get('arms', {}).get(base_key(key), {}).get('train_sizes', cfg['train']['train_sizes'])


def arch_of(cfg, key):
    """Architecture override of a matched-control arm (r2; {} for every other key): fmodel.FEmu keyword arguments."""
    return dict(cfg.get('arms', {}).get(base_key(key), {}).get('arch', {}))


def train_on_quench_of(cfg, key):
    """E6 arm: False drops the critical-quench frames (equilibrium frames only)."""
    return cfg.get('arms', {}).get(base_key(key), {}).get('train_on_quench', cfg['train']['train_on_quench'])


def models(cfg, out=None):
    """[(model name, key, seed, existing?)] in a fixed order; key = structure or arm name (with `out`: + queued extension arms)."""
    return [(f'{s}_s{k}', s, k, s in cfg['existing']) for s in keys(cfg, out) for k in seeds_of(cfg, s)]


def ext_decision(out, key):
    return _read_json(out / 'pred' / 'ext' / f'{key}.json')


def same_as_base(out, name):
    """True once an extension model's manifest says its selected checkpoint is the base model's (no new rollouts needed)."""
    return bool((_read_json(out / 'pred' / 'models' / name / 'net.manifest.json') or {}).get('same_as_base'))


def decide_ext(cfg, out):
    """S5 trigger, decided once per trained key when all of its seeds are trained (exclusive-link JSON in pred/ext/, so it
    is in the locked prediction set): the extension arm '<key>-ext' is queued iff the selected checkpoint of at least
    cfg extension.min_seeds seeds ends on the flag cfg extension.flag ('iters_max': the largest iteration budget among
    the seed's candidates, i.e. the one-round edge expansion did not find an interior optimum). Reused (existing) nets are
    not extended (the retrain control is). Returns True when every trained key has its decision."""
    ec = cfg.get('extension'); ok = True
    if not ec:
        return True
    for key in [k for k in keys(cfg, out) if not k.endswith(EXT)]:   # failed keys never decide (M3)
        if key in cfg['existing'] or ext_decision(out, key) is not None:
            continue
        ms = [f'{key}_s{k}' for k in seeds_of(cfg, key)]
        if not all(is_done(out, dict(id=f'train_{m}', file=f'pred/models/{m}/net.pt')) for m in ms):
            ok = False; continue
        per = {}
        for m in ms:
            sel = json.loads((out / 'pred' / 'models' / m / 'selection.json').read_text())
            per[m] = dict(chosen=sel['chosen']['name'], edge_flags_final=sel['edge_flags_final'], flagged=ec['flag'] in sel['edge_flags_final'])
        n = sum(v['flagged'] for v in per.values()); (out / 'pred' / 'ext').mkdir(parents=True, exist_ok=True)
        _link_json(out / 'pred' / 'ext' / f'{key}.json', dict(key=key, flag=ec['flag'], min_seeds=ec['min_seeds'], n_flagged=n, n_seeds=len(ms),
                                                             triggered=bool(n >= ec['min_seeds']), per_model=per))
    return ok


def split_model(name):
    s, k = name.rsplit('_s', 1); return s, int(k)


def recipe_check(cfg):
    """The training recipe in cfg must be the I5 emu recipe (studies/headtohead/MAIN_OUT/s0/cfg_effective.json, method
    emu_s1) in every field that enters training and selection; only type/variant/seed differ. Also every structure name
    must parse to its declared (ar, rf, hist), and the existing AR4-RF5 entry must be the C4r5 variant."""
    t = cfg['train']; ref = json.loads(resolve(t['recipe_ref']).read_text())['methods'][t['recipe_ref_method']]; bad = []
    for k in ('train_sizes', 'train_on_quench', 'quench_fraction', 'selection'):
        if t[k] != ref[k] and not (cfg.get('smoke') and k == 'selection'):   # smoke cfgs (tests only) may shrink the grid
            bad.append(k)
    for n, st in cfg['structures'].items():
        if struct_of(n) != st:
            bad.append(f'structure {n} != {st}')
    for n, e in cfg['existing'].items():
        if e['type'] != 'p2' or e['variant'] != 'C4r5' or cfg['structures'][n] != dict(ar=4, rf=5, hist=1):
            bad.append(f'existing {n} is not C4r5 = AR4-RF5')
    for n in list(cfg['structures']) + list(cfg.get('arms', {})) + list(cfg.get('seeds_by_key', {})):
        if n.endswith(EXT) or (n in cfg.get('seeds_by_key', {}) and (n in cfg['existing'] or n not in list(cfg['structures']) + list(cfg.get('arms', {})))):
            bad.append(f'key {n}: reserved suffix, or seeds_by_key for an unknown / reused key')
    for n, a in cfg.get('arms', {}).items():
        # an arm may only (i) restrict train_sizes to a non-empty subset of the recipe's (E10) and/or (ii) set
        # train_on_quench False (E6); with neither it is a fresh retrain of its structure under the recipe (retrain control)
        ok = n not in cfg['structures'] and a.get('struct') in cfg['structures'] and not set(a) - {'struct', 'train_sizes', 'train_on_quench', 'arch', 'note'}
        if 'arch' in a:   # matched control (r2): fixed depth; width either 64 or the smallest width reaching the declared parameter target
            ar_ = a['arch']; mc = cfg.get('matched_control') or {}; sp = cfg['structures'].get(a.get('struct')) or {}
            ok = ok and set(ar_) == {'rf_mode', 'depth', 'hidden'} and ar_['rf_mode'] == 'fixeddepth' and ar_['depth'] == mc.get('depth') and 'train_sizes' not in a and 'train_on_quench' not in a
            ok = ok and bool(sp) and ar_['hidden'] in (64, fmodel.width_for_params(dict(sp, rf_mode='fixeddepth', depth=ar_['depth']), mc.get('target_params', 0)))
        ok = ok and ('train_sizes' not in a or (a['train_sizes'] and set(a['train_sizes']) <= set(t['train_sizes'])))
        ok = ok and a.get('train_on_quench', False) is False
        if not ok:
            bad.append(f'arm {n} may only restrict train_sizes, set train_on_quench False, or be a matched control (arch) of an existing structure')
    if bad:
        raise RuntimeError(f'training recipe differs from the I5 recipe: {bad}')
    return dict(ref=str(resolve(t['recipe_ref'])), ref_sha256=lock.sha256(resolve(t['recipe_ref'])), fields_equal=['train_sizes', 'train_on_quench', 'quench_fraction', 'selection'])


def recipe_sha(cfg, key):
    tr = {k: cfg['train'][k] for k in ('train_sizes', 'train_on_quench', 'quench_fraction', 'selection')}
    tr['train_sizes'] = train_sizes_of(cfg, key); tr['train_on_quench'] = train_on_quench_of(cfg, key)
    d = dict(train=tr, contract_id=cfg['contract_id'])
    if arch_of(cfg, key):
        d['arch'] = arch_of(cfg, key)
    if key.endswith(EXT):
        d['extension'] = 'one more doubling of the iteration budget at the selected lr'
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ jobs

def eval_models(cfg, out=None):
    """Models that are rolled out: all, except extension models whose selected checkpoint is the base model's."""
    return [m for m in models(cfg, out) if not (out is not None and m[1].endswith(EXT) and same_as_base(out, m[0]))]


def jobs(cfg, out=None):
    """train: one job per new (key, seed); hires: the high-resolution contract-only criterion of every evaluated model
    (S3, recorded only); emu: model x period at cfg L; small: microscopic drive runs at the small sizes (baseline inputs,
    E10); truth: period at cfg L. With `out`, the extension arms queued by the recorded trigger decisions are included
    (their train job depends on the base model's; rollouts are skipped when the extension changes nothing)."""
    J = []; L = cfg['L']
    for name, st, seed, ex in models(cfg, out):
        if not ex:
            J.append(dict(stage='train', role=name, id=f'train_{name}', file=f'pred/models/{name}/net.pt', blocks=0,
                          deps=[f'train_{base_key(st)}_s{seed}'] if st.endswith(EXT) else []))
    for name, st, seed, ex in eval_models(cfg, out) if cfg.get('hires') else []:
        J.append(dict(stage='hires', role=name, id=f'hires_{name}', file=f'pred/hires_{name}.npz', blocks=0, deps=[] if ex else [f'train_{name}']))
    for r in cfg['periods']:
        P = r['P']
        for name, st, seed, ex in eval_models(cfg, out):
            J.append(dict(stage='emu', role=name, P=P, L=L, chains=cfg['chains'], id=f'{name}_P{P}_L{L}', file=f'pred/{name}_P{P}_L{L}.npz',
                          deps=[] if ex else [f'train_{name}'], hist=spec(cfg, st)['hist']))
        J += [dict(stage='small', role='small', P=P, L=Ls, chains=cfg['chains'], id=f'small_P{P}_L{Ls}', file=f'pred/small_P{P}_L{Ls}.npz', deps=[])
              for Ls in cfg.get('small_sizes', [])]
        J.append(dict(stage='truth', role='truth', P=P, L=L, chains=cfg['chains'], id=f'truth_P{P}_L{L}', file=f'truth/truth_P{P}_L{L}.npz', deps=[]))
    for j in J:
        if j['stage'] not in ('train', 'hires'):
            p = proto_of(cfg, j['P']); j['blocks'] = cfg['burn'] + p['period'] * p['n_periods'] // TAU; j['nrec'] = len(schedule(p)[1])
    ids = [j['id'] for j in J]
    if len(set(ids)) != len(ids):
        raise RuntimeError('duplicate job ids')
    return J


def exhausted(out, j, cfg):
    return len(failed_cards(out, j)) > cfg['jobs']['retries'] and not is_done(out, j)


# ------------------------------------------------------------------------------------------------ kernels

_KERNELS = {}


def contract_of(cfg, verify=False):
    C = Contract(resolve(cfg['contract']), verify=verify)
    if contract_id(C.dir) != cfg['contract_id']:
        raise RuntimeError(f"contract {C.dir} has id {contract_id(C.dir)}, cfg says {cfg['contract_id']}")
    return C


def model_kernel(cfg, out, name):
    """(kernel, net sha256). Existing AR4-RF5: h2h.load_trained with the I5 manifest (provenance-verified, hash frozen in
    cfg). New structures: the manifest written by the train job must carry this net's hash, the contract id, the
    structure, the seed and the recipe hash of this cfg; the directory must be one consistent bundle whose net.pt equals the
    selection record's chosen candidate weights (verify_model, F01); and the done record of the train job must carry the
    hashes of exactly this net, this selection record, this manifest and this bundle listing."""
    if name in _KERNELS:
        return _KERNELS[name]
    st, seed = split_model(name); s = spec(cfg, st); C = contract_of(cfg)
    if st in cfg['existing']:
        e = cfg['existing'][st]; nc = e['nets'][str(seed)]; path = resolve(nc['net']); sha = lock.sha256(path)
        if sha != nc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {nc["sha256"]}')
        k, prov = h2h.load_trained(dict(type=e['type'], variant=e['variant']), path, C)
        if not prov.get('headline') or prov['provenance']['contract_id'] != cfg['contract_id']:
            raise RuntimeError(f'{name}: provenance not verified: {prov}')
    else:
        d = out / 'pred' / 'models' / name; path = d / 'net.pt'; v = verify_model(out, name); sha = v['net_sha256']; man = json.loads((d / 'net.manifest.json').read_text())
        dr = done_rec(out, dict(id=f'train_{name}'))
        want = dict(net_sha256=sha, contract_id=cfg['contract_id'], key=st, struct=struct_key(cfg, st), seed=seed, recipe_sha256=recipe_sha(cfg, st),
                    train_sizes=train_sizes_of(cfg, st), train_on_quench=train_on_quench_of(cfg, st), **s)
        if st.endswith(EXT):
            want['extended_from'] = f'{base_key(st)}_s{seed}'
        if arch_of(cfg, st):
            want['arch'] = arch_of(cfg, st)
        bad = [k for k, x in want.items() if man.get(k) != x]
        bad += [] if dr and dr['sha256'] == sha and all(dr.get(q) == v[q] for q in ('selection_sha256', 'manifest_sha256', 'bundle_sha256')) else ['train done record (net / selection / manifest / bundle hashes)']
        if bad:
            raise RuntimeError(f'{name}: manifest/done check failed: {bad}')
        k = factory_of(s, arch_of(cfg, st))(); k.emu.load_state_dict(torch.load(path, map_location=DEV), strict=True); k.eval()
    if (k.hist, k.ar) != (s['hist'], s['ar']):
        raise RuntimeError(f'{name}: kernel (hist, ar) = {(k.hist, k.ar)} != structure {s}')
    _KERNELS[name] = (k, sha)
    return _KERNELS[name]


# ------------------------------------------------------------------------------------------------ training

BUNDLE_FILES = ('net.pt', 'selection.json', 'net.manifest.json')


def _sha_dir(d):
    """{file name: sha256} of the regular files directly in d."""
    return {f.name: lock.sha256(f) for f in sorted(Path(d).iterdir()) if f.is_file()}


def _write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())


def _publish_dir(src, dst):
    """Atomic publication of a complete directory: os.rename onto a path that does not exist (one rename = all files or
    none; a non-empty destination makes the rename fail, so the first publisher wins and nothing is ever mixed).
    Returns True if this call published src; False if dst already existed (src is then removed)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        try:
            if dst.exists():
                raise FileExistsError(dst)
            os.rename(src, dst); return True
        except OSError:
            if dst.exists():
                shutil.rmtree(src, ignore_errors=True); return False
            # MINOR 4 (r2c): the rename failed but dst is not visible - e.g. an NFS negative dentry for a directory another
            # host has just created; re-read the parent directory and retry (bounded) before treating it as an error
            os.listdir(dst.parent); time.sleep(1 + i)
    raise RuntimeError(f'cannot publish {src} -> {dst} (rename fails and the destination stays invisible)')


def roll_name(cand, sel_cfg):
    r = sel_cfg['rollout']; return cand + f".roll_{r['chains']}_{r['burn']}_{r['nrec']}.json"


def cand_bundle_ok(b, cand, sel_cfg):
    """A candidate bundle is one directory holding the candidate's weights, its training record and its rollout score,
    all written by ONE attempt, plus bundle.json with their hashes. Returns True if complete and unchanged."""
    m = _read_json(b / 'bundle.json'); need = {cand + '.pt', cand + '.json', roll_name(cand, sel_cfg)}
    return bool(m) and set(m.get('files', {})) == need and all((b / f).is_file() and lock.sha256(b / f) == h for f, h in m['files'].items())


def _publish_cands(out, priv, work, sel_cfg, own, who):
    """F01 (candidate cache): every candidate of the attempt's private flat cache that is complete (weights + record +
    rollout score) and not yet in the shared work cache OUT/work/sel/<model>/ is published as ONE directory by an
    atomic rename, so a shared candidate never combines files of different attempts. Not published if the claim is lost."""
    for fj in sorted(priv.glob('cand_*.json')):
        cand = fj.name[:-5]
        if '.roll_' in fj.name or (work / cand).exists() or not own():
            continue
        fs = [cand + '.pt', cand + '.json', roll_name(cand, sel_cfg)]
        if not all((priv / f).is_file() for f in fs):
            continue
        b = out / 'tmp' / f'cand_{work.name}.{cand}.{uuid.uuid4().hex[:8]}'; b.mkdir(parents=True)
        for f in fs:
            shutil.copyfile(priv / f, b / f)
        _write_json(b / 'bundle.json', dict(candidate=cand, files={f: lock.sha256(b / f) for f in fs}, **who)); _publish_dir(b, work / cand)


def _private_cache(out, name, work, sel_cfg):
    """A fresh per-attempt FLAT cache (the layout the frozen select_and_train reads), seeded with the complete candidate
    bundles of the shared work cache: a restarted job resumes at candidate granularity."""
    priv = out / 'tmp' / f'sel_{name}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}'; priv.mkdir(parents=True)
    for b in sorted(work.iterdir()) if work.exists() else []:
        if b.is_dir() and cand_bundle_ok(b, b.name, sel_cfg):
            for f in json.loads((b / 'bundle.json').read_text())['files']:
                shutil.copyfile(b / f, priv / f)
    return priv


def rv_choice(cands, roll):
    """The frozen 'rollout_val' choice of h2hlib.kernels.select_and_train: smallest score, exact ties broken by (fewest
    iterations, smallest lr, name). Re-stated here only for the extension arm, whose candidate set is not a grid
    (tests_dstr.py checks that it reproduces the frozen choice on the I5 selection records)."""
    return sorted(cands, key=lambda c: (roll[c['name']]['score'], c['iters'], c['lr'], c['name']))[0]


def check_finite(sel, name):
    """M3 (r2c). A candidate that diverged during training (non-finite validation NLL, training loss or weights, or a
    rollout that could not be scored) is recorded with rollout-validation score +inf and diverged=True (score_candidate),
    so the frozen selection rule (smallest score) never chooses it. Any OTHER non-finite score (NaN sorts arbitrarily) is
    an error; a model whose chosen candidate diverged (= every candidate diverged) fails. Returns the diverged names."""
    rv = sel.get('rollout_val') or {}; div = sorted(n for n, r in rv.items() if r.get('diverged'))
    bad = [n for n, r in rv.items() if not r.get('diverged') and not np.isfinite(r['score'])]
    bad += [c['name'] for c in sel['candidates'] if c['name'] not in div and not np.isfinite(c['val_nll'])]
    if bad or not rv or sel['chosen']['name'] not in rv:
        raise RuntimeError(f'{name}: non-finite or missing selection scores: {sorted(set(bad))}')
    if sel['chosen']['name'] in div:
        raise RuntimeError(f'{name}: every candidate diverged ({div})')
    return div


def finite_state(m):
    return all(bool(torch.isfinite(p).all()) for p in m.parameters())


def score_candidate(m, rec, va, sel_cfg, seed, priv):
    """Rollout-validation score of a trained candidate, cached as <cand>.roll_<...>.json: the frozen rollout_val_score with
    select_and_train's arguments; a diverged candidate (see check_finite) gets dict(score=inf, diverged=True, reason)."""
    rf = priv / roll_name(rec['name'], sel_cfg)
    if rf.exists():
        return json.loads(rf.read_text())
    why = None
    if not (np.isfinite(rec['val_nll']) and np.isfinite(rec.get('train_loss_last100', 0.)) and finite_state(m)):
        why = 'non-finite validation NLL, training loss or weights'
    else:
        try:
            r = rollout_val_score(m, va, sel_cfg['rollout'], seed)
            if not np.isfinite(r['score']):
                why = 'non-finite rollout-validation score'
        except RuntimeError as e:   # e.g. torch.multinomial on non-finite probabilities
            why = f'rollout failed: {e}'[:300]
    r = r if why is None else dict(score=float('inf'), diverged=True, reason=why, detail={}); _write_json(rf, r); return r


def expansion_of(sel_cfg, cands, roll):
    """The frozen edge expansion of select_and_train (one round): initial winner by the frozen rollout_val rule, its edge
    flags on the base grid, and the candidates it adds (lr x4 / lr /4 / iters x2), in the frozen order (sorted)."""
    init = rv_choice(cands, roll); edges = _edges(sel_cfg['lr'], sel_cfg['iters'], init['lr'], init['iters']); new = set()
    if edges and sel_cfg.get('expand_on_edge', True):
        if 'lr_max' in edges: new.add((init['lr'] * 4, init['iters']))
        if 'lr_min' in edges: new.add((init['lr'] / 4, init['iters']))
        if 'iters_max' in edges: new.add((init['lr'], init['iters'] * 2))
    return sorted(new)


def _manifest(cfg, C, name, st, seed, s, sel, k, extra=None):
    t = cfg['train']; sizes = train_sizes_of(cfg, st); tq = train_on_quench_of(cfg, st); a = arch_of(cfg, st)
    return dict(schema='dstr_net_manifest_v3', method=name, key=st, struct=struct_key(cfg, st), seed=seed, **s, hidden=a.get('hidden', 64), rf_mode=a.get('rf_mode', 'depth'),
                depth=a.get('depth'), arch=a, type='fmodel.FEmu+FieldEmu',
                contract_id=contract_id(C.dir), contract_J2=float(C.cfg['J2']), contract_sizes=list(C.sizes), contract_seed=int(C.cfg.get('seed', 0)),
                train_sizes=sizes, train_on_quench=tq, quench_fraction=t['quench_fraction'] if tq else 0., selection_cfg=t['selection'],
                recipe_sha256=recipe_sha(cfg, st), split=sel['split'], info_tier='A (contract coarse frames' + (' + contract quench frames)' if tq else ')'),
                n_params=sum(p.numel() for p in k.emu.parameters()),
                code_sha256={'kernels.py': lock.sha256(NEXT / 'headtohead' / 'h2hlib' / 'kernels.py'), 'fmodel.py': lock.sha256(FMODEL_PY),
                             'dstr.py': lock.sha256(HERE / 'dstr.py')},
                lr=sel['chosen']['lr'], iters=sel['chosen']['iters'], selection_chosen=sel['chosen'],
                selection_edge_flags=dict(initial=sel.get('edge_flags_initial'), expansion=sel.get('expansion'), final=sel['edge_flags_final']), **(extra or {}))


def _emu_state(path):
    """Tensors of a weights file keyed like fmodel.FEmu's state dict ('net.<i>.weight'): net.pt holds exactly that; a
    candidate cache file holds the FieldEmu state ('emu.net.<i>.weight')."""
    sd = torch.load(path, map_location='cpu'); return {(k[4:] if k.startswith('emu.') else k): v for k, v in sd.items()}


def chosen_weights_path(out, name, sel):
    """The candidate-cache weights file the selection record names as chosen: in this model's own sel/, or - an extension
    model whose choice is one of the base model's candidates - in the base model's sel/."""
    cw = sel['chosen_weights']; d = out / 'pred' / 'models' / (name if cw['in'] == 'own' else sel['extended_from']); return d / 'sel' / cw['file']


def verify_model(out, name):
    """F01: the published model directory must be ONE consistent bundle. Checks: bundle.json lists exactly the files
    present (net.pt, selection.json, net.manifest.json, sel/*) with their hashes; the manifest carries the hashes of
    net.pt and of selection.json; the selection record's chosen candidate is the file sel/<chosen>.pt with the recorded
    hash; and the tensors of net.pt EQUAL the tensors of that candidate file (weights <-> selection record).
    Returns dict(net_sha256, selection_sha256, manifest_sha256, bundle_sha256); raises RuntimeError otherwise."""
    d = out / 'pred' / 'models' / name; b = _read_json(d / 'bundle.json'); bad = []
    if not b:
        raise RuntimeError(f'{name}: no readable bundle.json')
    have = {f.name: lock.sha256(f) for f in d.iterdir() if f.is_file() and f.name != 'bundle.json'}
    if have != b['files'] or set(have) != set(BUNDLE_FILES):
        bad.append('top-level files differ from bundle.json')
    if (_sha_dir(d / 'sel') if (d / 'sel').is_dir() else {}) != b['sel']:
        bad.append('sel/ differs from bundle.json')
    dirs = [p.name for p in d.iterdir() if p.is_dir() and p.name != 'sel'] + [f'sel/{p.name}' for p in ((d / 'sel').iterdir() if (d / 'sel').is_dir() else []) if p.is_dir()]
    if dirs:
        bad.append(f'unexpected subdirectories {sorted(dirs)}')
    man = _read_json(d / 'net.manifest.json') or {}; sel = _read_json(d / 'selection.json') or {}
    if man.get('net_sha256') != have.get('net.pt') or man.get('selection_sha256') != have.get('selection.json'):
        bad.append('manifest does not carry the hashes of net.pt and selection.json')
    cw = sel.get('chosen_weights') or {}
    if not bad and (cw.get('file') != sel['chosen']['name'] + '.pt' or man.get('chosen_weights') != cw):
        bad.append('chosen_weights does not name the chosen candidate')
    if not bad:
        p = chosen_weights_path(out, name, sel)
        if not p.is_file() or lock.sha256(p) != cw['sha256']:
            bad.append(f'chosen candidate weights {p.name} missing or changed')
        else:
            a, c = _emu_state(d / 'net.pt'), _emu_state(p)
            if set(a) != set(c) or not all(torch.equal(a[k], c[k]) for k in a):
                bad.append('net.pt is not the chosen candidate\'s weights')
        rv = sel.get('rollout_val') or {}; sc = man.get('selection_cfg') or {}
        if not sel.get('candidates') or set(rv) != {c['name'] for c in sel['candidates']}:
            bad.append('rollout_val does not cover exactly the candidates (or there are none)')
        elif rv_choice(sel['candidates'], rv)['name'] != sel['chosen']['name']:
            bad.append('chosen is not the frozen rule\'s choice (smallest rollout-validation score) of the recorded scores')
        for c in rv:
            if not sc:
                bad.append('manifest has no selection_cfg'); break
            own_f = d / 'sel' / roll_name(c, sc); base_f = out / 'pred' / 'models' / sel['extended_from'] / 'sel' / roll_name(c, sc) if sel.get('extended_from') else None
            f = own_f if own_f.is_file() else base_f
            if f is None or not f.is_file() or json.loads(f.read_text()) != rv[c]:
                bad.append(f'rollout_val[{c}] differs from its cached roll file'); break
    if bad:
        raise RuntimeError(f'{name}: inconsistent model bundle: {bad}')
    return dict(net_sha256=have['net.pt'], selection_sha256=have['selection.json'], manifest_sha256=have['net.manifest.json'], bundle_sha256=lock.sha256(d / 'bundle.json'))


def _publish_model(out, name, sel, man, priv, own, who, state=None, net_file=None, chosen_in='own'):
    """F01: net.pt, selection.json, net.manifest.json and the candidate cache sel/ are completed in a private directory
    and published by ONE atomic directory rename to pred/models/<model>/ (first publisher wins; files of different
    attempts cannot be combined). The selection record names its chosen candidate's weights file and hash; the manifest
    carries the hashes of net.pt and of selection.json; bundle.json lists every file hash. An attempt that no longer
    owns the claim does not publish. Returns (verify_model(...) of whatever is published, published_by_this_call), or
    (None, False) when nothing is published."""
    d = out / 'pred' / 'models' / name; b = out / 'tmp' / f'bundle_{name}.{uuid.uuid4().hex[:8]}'; (b / 'sel').mkdir(parents=True)
    for f in sorted(priv.iterdir()) if priv is not None else []:
        shutil.copyfile(f, b / 'sel' / f.name)
    if state is not None:
        torch.save(state, b / 'net.pt')
    else:
        shutil.copyfile(net_file, b / 'net.pt')
    cf = sel['chosen']['name'] + '.pt'; src = (b / 'sel' / cf) if chosen_in == 'own' else (out / 'pred' / 'models' / sel['extended_from'] / 'sel' / cf)
    sel = dict(sel, chosen_weights={'file': cf, 'sha256': lock.sha256(src), 'in': chosen_in}); _write_json(b / 'selection.json', sel)
    _write_json(b / 'net.manifest.json', dict(man, net_sha256=lock.sha256(b / 'net.pt'), selection_sha256=lock.sha256(b / 'selection.json'), chosen_weights=sel['chosen_weights']))
    _write_json(b / 'bundle.json', dict(model=name, files={f: lock.sha256(b / f) for f in BUNDLE_FILES}, sel=_sha_dir(b / 'sel'), **who))
    if not own():
        shutil.rmtree(b, ignore_errors=True)
        return None, False
    pub = _publish_dir(b, d); return verify_model(out, name), pub


def train_done_rec(run, v, token, card):
    """Done marker of a train job: sha256 = the net (what is_done and the driver hash-check), bound to the selection record,
    the manifest and the bundle listing (F01)."""
    return dict(run, token=token, card=card, selection_sha256=v['selection_sha256'], manifest_sha256=v['manifest_sha256'], bundle_sha256=v['bundle_sha256'])


def run_train(cfg, out, j, say, own=lambda: True, who=None):
    """One (key, seed): I5 selection + training, identical to h2h.build_kernel's 'p2' branch with the factory replaced.
    Every base-grid candidate is trained by the frozen train_candidate on the chain split select_and_train makes, and
    scored at once by the frozen rollout_val_score with select_and_train's arguments (so its cached score is the value
    select_and_train would compute; tests_dstr.py compares the two paths); the final frozen select_and_train call (edge
    expansion, choice) re-uses the flat private cache. Candidates are published as per-attempt bundles into
    OUT/work/sel/<model>/ (resume at candidate granularity) and the model as one atomic bundle (_publish_model).
    Returns (verify dict of the published model, run facts) or (None, run facts) if the claim was lost before publication."""
    name = j['role']; st, seed = split_model(name); who = who or {}
    if st.endswith(EXT):
        return run_train_ext(cfg, out, j, say, own, who)
    s = spec(cfg, st); t = cfg['train']; recipe_check(cfg); sizes = train_sizes_of(cfg, st); tq = train_on_quench_of(cfg, st)
    (out / 'tmp').mkdir(exist_ok=True); work = out / 'work' / 'sel' / name
    # E10 arm: L <= 16 frames only (training AND rollout validation); E6 arm: no quench entries (every iteration is an
    # equilibrium iteration, quench_fraction is then inert; the rollout-validation score never used quench entries)
    C = contract_of(cfg, verify=True); data = C.training_data(sizes, quench=tq); sel_cfg = t['selection']; fac = factory_of(s, arch_of(cfg, st))
    t0 = time.time(); say(f'training {st} seed {seed} (hist {s["hist"]}, rf {s["rf"]}, ar {s["ar"]}, arch {arch_of(cfg, st) or "default"}, train sizes {sizes}, quench frames {tq})')
    priv = _private_cache(out, name, work, sel_cfg); tr, va, _ = chain_split(data, sel_cfg.get('val_frac', .25), sel_cfg.get('split_seed', 20261020))
    cands, roll = [], {}

    def one(lr, it):
        if not own():   # MINOR 2 (r2c): an attempt that lost its claim stops before the next candidate
            raise Interrupted(f'{name}: claim lost before candidate lr {lr:g}, {it} iterations')
        m, rec = train_candidate(fac, tr, va, lr, it, seed, t['quench_fraction'], sel_cfg.get('eval_every'), priv); roll[rec['name']] = score_candidate(m, rec, va, sel_cfg, seed, priv)
        cands.append(rec); del m; _publish_cands(out, priv, work, sel_cfg, own, who)
    for lr in sel_cfg['lr']:
        for it in sel_cfg['iters']:
            one(lr, it)
    for lr, it in expansion_of(sel_cfg, cands, roll):   # the frozen expansion candidates, trained and scored here too (divergence handled)
        one(lr, it)
    del tr, va
    if not own():
        raise Interrupted(f'{name}: claim lost before the selection')
    torch.manual_seed(seed)   # (select_and_train seeds again before every candidate; kept for symmetry with build_kernel)
    k, sel = select_and_train(fac, data, sel_cfg, seed, quench_fraction=t['quench_fraction'], cache=priv)
    if sorted(c['name'] for c in sel['candidates']) != sorted(roll):   # the frozen call found every candidate (incl. expansions) in the cache
        raise RuntimeError(f'{name}: candidates of the frozen selection differ from the trained ones')
    div = check_finite(sel, name); _publish_cands(out, priv, work, sel_cfg, own, who); tr_s = time.time() - t0
    run = dict(job=j['id'], host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
               seconds_this_attempt=tr_s, chosen=sel['chosen'], expansion=sel['expansion'], diverged=div)
    v, pub = _publish_model(out, name, sel, _manifest(cfg, C, name, st, seed, s, sel, k, dict(diverged_candidates=div)), priv, own, who, state=k.emu.state_dict())
    shutil.rmtree(priv, ignore_errors=True); return v, dict(run, published_by_this_attempt=pub)


def ext_candidate(bsel):
    """(lr, iters) of the extension candidate of a base selection record: the selected learning rate and twice the largest
    iteration budget among the model's candidates."""
    return bsel['chosen']['lr'], 2 * max(int(c['iters']) for c in bsel['candidates'])


def run_train_ext(cfg, out, j, say, own=lambda: True, who=None):
    """Extension arm (S5): ONE more candidate (ext_candidate) is trained from the same initialisation, on the same train
    chains, by the frozen train_candidate, and scored by the frozen rollout_val_score on the same validation chains; the
    selection is repeated over the base model's candidates plus this one with the frozen rule (rv_choice). If the base
    choice stands, the published net is a byte copy of the base net and the manifest says same_as_base (no rollouts).
    The base model is read from its published (verified) bundle; the result is published as one bundle (F01)."""
    name = j['role']; st, seed = split_model(name); bname = f'{base_key(st)}_s{seed}'; s = spec(cfg, st); t = cfg['train']; recipe_check(cfg); who = who or {}
    bd = out / 'pred' / 'models' / bname; (out / 'tmp').mkdir(exist_ok=True); work = out / 'work' / 'sel' / name; verify_model(out, bname)
    bsel = json.loads((bd / 'selection.json').read_text()); lr, it = ext_candidate(bsel); sel_cfg = t['selection']
    C = contract_of(cfg, verify=True); data = C.training_data(train_sizes_of(cfg, st), quench=train_on_quench_of(cfg, st))
    tr, va, man = chain_split(data, sel_cfg.get('val_frac', .25), sel_cfg.get('split_seed', 20261020))
    if man != bsel['split']:
        raise RuntimeError(f'{name}: chain split differs from the base model\'s')
    t0 = time.time(); say(f'extension of {bname}: candidate lr {lr:g}, {it} iterations'); priv = _private_cache(out, name, work, sel_cfg)
    if not own():
        raise Interrupted(f'{name}: claim lost before the extension candidate')
    m, rec = train_candidate(factory_of(s, arch_of(cfg, st)), tr, va, lr, it, seed, t['quench_fraction'], sel_cfg.get('eval_every'), priv); rec = dict(rec, extension=True)
    rf = priv / roll_name(rec['name'], sel_cfg); score_candidate(m, rec, va, sel_cfg, seed, priv)
    if rec['name'] in bsel['rollout_val']:
        raise RuntimeError(f'{name}: the extension candidate already exists in the base selection')
    _publish_cands(out, priv, work, sel_cfg, own, who)
    roll = dict(bsel['rollout_val'], **{rec['name']: json.loads(rf.read_text())}); cands = list(bsel['candidates']) + [rec]
    ch = rv_choice(cands, roll); same = ch['name'] != rec['name']
    sel = dict(candidates=cands, chosen=dict(lr=ch['lr'], iters=ch['iters'], val_nll=ch['val_nll'], name=ch['name']), criterion=bsel['criterion'], rollout_val=roll,
               extended_from=bname, extension=[lr, it], base_chosen=bsel['chosen'], base_selection_sha256=lock.sha256(bd / 'selection.json'), same_as_base=same, split=bsel['split'],
               edge_flags_initial=bsel['edge_flags_final'], expansion=list(bsel.get('expansion', [])) + [[lr, it]],
               edge_flags_final=_edges(sorted({c['lr'] for c in cands}), sorted({c['iters'] for c in cands}), ch['lr'], ch['iters']),
               rule='frozen rollout_val rule over the base candidates plus one extension candidate (selected lr, 2 x the largest iteration budget)')
    div = check_finite(sel, name); tr_s = time.time() - t0
    extra = dict(extended_from=bname, extension=[lr, it], same_as_base=same, diverged_candidates=div)
    run = dict(job=j['id'], host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
               seconds_this_attempt=tr_s, chosen=sel['chosen'], expansion=sel['expansion'], same_as_base=same)
    v, pub = _publish_model(out, name, sel, _manifest(cfg, C, name, st, seed, s, sel, m, extra), priv, own, who, state=None if same else m.emu.state_dict(),
                            net_file=bd / 'net.pt' if same else None, chosen_in='base' if same else 'own')
    shutil.rmtree(priv, ignore_errors=True)
    if v is not None and json.loads((out / 'pred' / 'models' / name / 'selection.json').read_text()).get('same_as_base') and v['net_sha256'] != lock.sha256(bd / 'net.pt'):
        raise RuntimeError(f'{name}: same_as_base but the published net differs from the base net')
    return v, dict(run, published_by_this_attempt=pub)


# ------------------------------------------------------------------------------------------------ contract-only criteria (S3)

def chain_moments(fr, chunk=100):
    """Per-chain time averages of m^2 and m^4 over ALL stored frames of contract frames fr int8 [nf, B, l, l] (values 0..4):
    the reference moments of h2hlib.kernels.rollout_val_score, per chain. Returns float64 arrays [B], [B]."""
    m2 = torch.zeros(fr.shape[1], dtype=torch.float64); m4 = torch.zeros_like(m2)
    for a in range(0, fr.shape[0], chunk):
        m = ((fr[a:a + chunk].float() - 2) / 2).mean((2, 3)).double(); m2 += (m ** 2).sum(0); m4 += (m ** 4).sum(0)
    return (m2 / fr.shape[0]).numpy(), (m4 / fr.shape[0]).numpy()


def rv_entry_score(m2r, m4r, m2v, m4v):
    """Entry score of rollout_val_score from per-temperature moments: E_U4 (RMS over T of the U4 difference) + E_m2 (mean
    over T of |m2 ratio - 1|). Returns (score, E_U4, E_m2)."""
    U4r, U4v = 1 - m4r / (3 * m2r ** 2), 1 - m4v / (3 * m2v ** 2)
    eu = float(np.sqrt(np.mean((U4r - U4v) ** 2))); em = float(np.mean(np.abs(m2r / m2v - 1))); return eu + em, eu, em


def stage_floor(cfg, out):
    """Noise floor of the selection criterion, from the contract only (the auditor's floor.py): the 'rollout' is replaced by
    microscopic data itself - for every equilibrium entry and temperature, `chains` (= the selection's rollout chains)
    TRAIN chains drawn without replacement, all stored frames - and scored against the VALIDATION chains exactly like a
    candidate (rv_entry_score; mean over entries). An exact model would score about this much from sampling alone (the
    contract chains' time averages span nframes x TAU sweeps, a rollout nrec steps: an estimate, not an identity).
    nrep draws -> mean and SD. One floor per distinct training-size set (L <= 24 and, for E10, L = 16).
    Written once to pred/criterion_floor.json (locked)."""
    f = out / 'pred' / 'criterion_floor.json'
    if f.exists():
        return json.loads(f.read_text())
    fc = cfg['criterion_floor']; sel = cfg['train']['selection']; C = contract_of(cfg); res = dict(definition=stage_floor.__doc__, nrep=fc['nrep'], chains=sel['rollout']['chains'], sets={})
    for sizes in sorted({tuple(train_sizes_of(cfg, k)) for k in keys(cfg)}):
        tr, va, man = chain_split(C.training_data(list(sizes), quench=False), sel.get('val_frac', .25), sel.get('split_seed', 20261020))
        rs = np.random.RandomState(dxi.seed_of('criterion_floor', *sizes) % 2 ** 32); ent = []
        for (ft, Tt, _), (fv, Tv, _) in zip(tr, va):
            Tt, Tv = np.asarray(Tt, float), np.asarray(Tv, float); grid = np.unique(np.round(Tv, 7)); a2, a4 = chain_moments(ft); v2, v4 = chain_moments(fv)
            ent.append(dict(grid=grid, it=[np.flatnonzero(np.isclose(Tt, x)) for x in grid], a2=a2, a4=a4,
                            m2v=np.array([v2[np.isclose(Tv, x)].mean() for x in grid]), m4v=np.array([v4[np.isclose(Tv, x)].mean() for x in grid])))
        reps = []
        for _ in range(fc['nrep']):
            sc = []
            for e in ent:
                pick = [rs.choice(ix, sel['rollout']['chains'], replace=False) for ix in e['it']]
                sc.append(rv_entry_score(np.array([e['a2'][p].mean() for p in pick]), np.array([e['a4'][p].mean() for p in pick]), e['m2v'], e['m4v']))
            reps.append(sc)
        r = np.array(reps); tot = r[:, :, 0].mean(1)
        res['sets']['_'.join(map(str, sizes))] = dict(sizes=list(sizes), split=[m['val_idx_sha256'] for m in man], mean=float(tot.mean()), sd=float(tot.std(ddof=1)),
                                                     min=float(tot.min()), max=float(tot.max()), per_entry_mean=r.mean(0).tolist(), n_train_per_T=int(min(len(i) for i in ent[0]['it'])))
    f.parent.mkdir(parents=True, exist_ok=True); _link_json(f, res); print('criterion floor', {k: (round(v['mean'], 5), round(v['sd'], 5)) for k, v in res['sets'].items()}, flush=True)
    return json.loads(f.read_text())


def run_hires(cfg, out, j):
    """High-resolution contract-only criterion of a SELECTED checkpoint (S3; recorded only - the frozen selection is not
    touched): equilibrium rollouts with cfg hires.chains chains per temperature (burn / nrec of the selection) at every
    hires size, against the moments of ALL contract chains (train + validation, 128 per temperature, all frames). Not a
    held-out score: the reference includes the chains the model was trained on. RNG label ('hires', 'hires|<model>', L).
    Stores the per-chain rollout moments and the per-chain contract moments, so the score and its resampling need only
    this file. Returns (arrays, run facts)."""
    hc = cfg['hires']; name = j['role']; k, sha = model_kernel(cfg, out, name); C = contract_of(cfg); t0 = time.time()
    arrs = dict(meta=json.dumps(dict(job=j['id'], net_sha256=sha, key=split_model(name)[0], **hc, rng_label=repr(('hires', f'hires|{name}', 'L'))), sort_keys=True))
    for L in hc['sizes']:
        fr, T, _ = C.training_data([L], quench=False)[0]; Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7)); c2, c4 = chain_moments(fr)
        ix = [np.flatnonzero(np.isclose(Tn, x)) for x in grid]; n = min(len(i) for i in ix)
        c = eq_curve('emu', k, L, grid, hc['chains'], hc['burn'], hc['nrec'], f'hires|{name}', label='hires')
        arrs.update({f'T_L{L}': grid, f'm2_L{L}': c['m2'], f'm4_L{L}': c['m4'], f'ref_m2_L{L}': np.array([c2[i[:n]] for i in ix]), f'ref_m4_L{L}': np.array([c4[i[:n]] for i in ix])})
    return arrs, dict(job=j['id'], host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
                      seconds_this_attempt=time.time() - t0, net_sha256=sha)


def hires_score(d, sizes):
    """Score of a hires npz on `sizes`: rv_entry_score per size from chain means, mean over sizes; with per-size detail."""
    det = {}
    for L in sizes:
        sc, eu, em = rv_entry_score(d[f'm2_L{L}'].mean(1), d[f'm4_L{L}'].mean(1), d[f'ref_m2_L{L}'].mean(1), d[f'ref_m4_L{L}'].mean(1)); det[f'L{L}'] = dict(score=sc, E_U4=eu, E_m2=em)
    return dict(score=float(np.mean([v['score'] for v in det.values()])), detail=det)


# ------------------------------------------------------------------------------------------------ runner for hist > 1

@torch.no_grad()
def run_driven_h(kind, kernel, L, p, chains, burn, label, J2=0., ckpt=None, ckpt_min_s=0., seg_max=1000, segmented=True,
                 stop_after=None, chunk=256, log=None, progress=None, remove_ckpt=True, resume=None, abort=None, lineage=None, who=None):
    """dxi.run_driven for an emulator of any hist: identical schedule, RNG label, initial state (kernel_init_eq,
    history = the initial frame repeated, as kernel_run), observables and outputs; the only difference is that the
    whole history ys [B, hist, l, l] is carried across segment cuts and stored in checkpoints, so segmentation is exact
    for hist > 1 (dxi.run_driven refuses segmented runs unless hist == 1). For hist == 1 it is bitwise dxi.run_driven."""
    if kind != 'emu':
        raise ValueError('run_driven_h is for emulators; truth uses dxi.run_driven')
    Tk, rec, ts = schedule(p); B = chains; K = len(Tk); l = L // 2; N = burn + K; g = gen(*label); H = kernel.hist
    want = {int(k): i for i, k in enumerate(rec)}; meter = SkMeter(L, B, chunk)
    R = {k: torch.zeros(len(rec), B, device=DEV) for k in REC}
    Sk = torch.zeros(len(rec), l, l // 2 + 1, device=DEV); SkA = torch.zeros_like(Sk)
    T0 = torch.full((B,), float(Tk[0]), device=DEV)
    sched = lambda k: T0 if k < burn else torch.full((B,), float(Tk[k - burn]), device=DEV)

    def obs(k, y):
        if abort is not None and abort.is_set():
            raise Interrupted(f'aborted at block {k + 1} (claim lost)')
        i = want.get(k - burn)
        if i is not None:
            R['m'][i] = y.mean((1, 2)); R['ec'][i] = coarse_energy(y)
            o, a, b = meter(y); Sk[i] = a; SkA[i] = b
            for q, v in o.items():
                R[q][i] = v
    cyc = p['period'] // TAU; cuts = [N]
    if segmented:
        cuts = sorted(set(range(seg_max, N, seg_max)) | {burn + c * cyc for c in range(p['n_periods'] + 1)} - {0})
    sig = repr(('emu_hist', H, L, B, burn, J2, sorted(p.items()), tuple(label))); k0 = 0; ys = None; best = None
    for cp in (resume if resume is not None else ([ckpt] if ckpt else [])):
        if not Path(cp).exists():
            continue
        try:
            ck = torch.load(cp, map_location='cpu', weights_only=False)
        except Exception as e:
            print('checkpoint unreadable, ignored:', cp, e, flush=True); continue
        if ck.get('sig') == sig and (best is None or ck['k'] > best['k']):
            best = ck; best['_path'] = Path(cp).name
    lin = []
    if best is not None:
        ck = best; k0 = ck['k']; nr = ck['nr']; ys = _dec(ck['state']); g.set_state(ck['gen'])
        lin = list(ck.get('lineage', [])) + [dict(resumed_from=ck['_path'], k0=k0)]
        for q in REC:
            R[q][:nr] = ck['R'][q].to(DEV)
        Sk[:nr] = ck['Sk'].to(DEV); SkA[:nr] = ck['SkA'].to(DEV)
        if log:
            log(f'resumed at block {k0}/{N}')
        if progress:
            progress(k0, N)
    if ys is None:
        ys = kernel_init_eq(B, l, g)[:, None].repeat(1, H, 1, 1)
    last = time.time(); nseg = 0
    for c in cuts:
        if c <= k0:
            continue
        b0 = k0
        for jj in range(c - b0):   # = h2hlib.rollout.kernel_run without re-initialising the history
            yn = kernel.step(ys, sched(b0 + jj), g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1); obs(b0 + jj, yn)
        k0 = c; nseg += 1; stop = stop_after is not None and nseg >= stop_after and k0 < N
        if ckpt and k0 < N and (stop or time.time() - last >= ckpt_min_s):
            nr = int(np.searchsorted(rec, k0 - burn)); tmp = str(ckpt) + f'.{HOST}.{os.getpid()}.tmp'
            lin.append(dict(who or {}, host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), k=k0))
            torch.save(dict(sig=sig, k=k0, nr=nr, lineage=lin, state=_enc(ys), gen=g.get_state(), R={q: v[:nr].cpu() for q, v in R.items()},
                            Sk=Sk[:nr].cpu(), SkA=SkA[:nr].cpu()), tmp)
            os.replace(tmp, ckpt); last = time.time()
        if log:
            log(f'block {k0}/{N}')
        if progress:
            progress(k0, N)
        if stop:
            raise Interrupted(f'stopped after {nseg} segments at block {k0}')
    if remove_ckpt and ckpt and Path(ckpt).exists():
        os.remove(ckpt)
    if lineage is not None:
        lineage[:] = lin
    return dict(t=ts, T=Tk[rec], **{q: v.cpu().numpy() for q, v in R.items()}, Sk=Sk.cpu().numpy(), SkA=SkA.cpu().numpy())


def run_job(cfg, out, j, token, log=None, progress=None, abort=None):
    """emu / truth job (dxi.run_job with this study's kernels): RNG label (rng_root, role, 'P<P>', L); truth role
    'truth|<sha16>' and lock_sha in the npz. Returns (arrays incl. deterministic meta, run facts for the done JSON)."""
    p = proto_of(cfg, j['P']); jc = cfg['jobs']; extra = {}; kernel = None; role = j['role']
    micro = j['stage'] in ('truth', 'small')
    meta = dict(job=j['id'], chains=j['chains'], burn=cfg['burn'], protocol=p, family='micro' if micro else 'emu')
    if j['stage'] == 'truth':
        role, d = truth_tag(out); extra['lock_sha'] = d
    elif j['stage'] == 'small':
        pass
    else:
        kernel, meta['net_sha256'] = model_kernel(cfg, out, role); meta['key'] = split_model(role)[0]; meta['hist'] = kernel.hist
    label = (cfg['rng_root'], role, f"P{j['P']}", j['L']); t0 = time.time(); (out / 'ckpt').mkdir(exist_ok=True); lin = []
    runner = dxi.run_driven if (micro or kernel.hist == 1) else run_driven_h
    meta['runner'] = runner.__module__ + '.' + runner.__name__
    r = runner('truth' if micro else 'emu', kernel, j['L'], p, j['chains'], cfg['burn'], label, J2=cfg['J2'],
               ckpt=out / 'ckpt' / f"{j['id']}.{token}.pt", resume=ckpts_of(out, j), ckpt_min_s=jc['ckpt_min_s'], seg_max=jc['seg_max'],
               chunk=cfg['fft_chunk'], log=log, progress=progress, remove_ckpt=False, abort=abort, lineage=lin,
               who=dict(token=token, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'))
    meta['rng_label'] = repr(label)
    run = dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
               device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', seconds_this_attempt=time.time() - t0, checkpoint_lineage=lin)
    return dict(meta=json.dumps(meta, sort_keys=True), **extra, **r), dict(meta, **run)


# ------------------------------------------------------------------------------------------------ worker

_UUID = {}


def card_uuid():
    """UUID of this worker's card (nvidia-smi; CUDA_VISIBLE_DEVICES is a PCI-bus index), None without one GPU index or on
    failure (GPU fault policy, docs/GPU_FAULT_POLICY.md)."""
    g = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if g not in _UUID:
        u = None
        if g.isdigit():
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader', '-i', g], capture_output=True, text=True, timeout=60)
                u = o.stdout.strip() or None if o.returncode == 0 else None
            except Exception:
                u = None
        _UUID[g] = u
    return _UUID[g]


def card_tag():
    """Identity of this card for fail / done records and quarantine: host, GPU index, card key host:GPU, UUID."""
    return dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), card=card_id(), card_uuid=card_uuid())


def _fail(out, j, tb):
    """Fail record (dxi format + the card UUID; GPU fault policy). kind: 'cuda_error' if the traceback names a CUDA /
    device error, 'non_finite' for a non-finite result (check_finite_output), else 'error'. Every kind counts as a failure
    of this card (a job never reruns on it) and toward its quarantine."""
    (out / 'fail').mkdir(exist_ok=True); low = tb.lower()
    kind = 'cuda_error' if any(x in low for x in ('cuda', 'cublas', 'cudnn', 'illegal memory', 'xid', 'ecc', 'device-side')) else 'non_finite' if 'non-finite output' in low else 'error'
    _put_json(out / 'fail' / f"{j['id']}.{uuid.uuid4().hex[:8]}.json", dict(card_tag(), kind=kind, error=tb))


QUARANTINED = 5   # worker exit code: this card is quarantined (the launcher does not restart it)


def quarantine_check(out, cfg):
    """GPU fault policy item 2: a card on which >= jobs.quarantine_jobs (2) DISTINCT jobs have failed takes no more work.
    The card is identified by its UUID when known (else host:GPU). The first worker that sees it writes
    OUT/QUARANTINE_<host>_<uuid or gpu> (exclusive; JSON with the failed jobs). A person releases the card by renaming that
    file to QUARANTINE_<...>.released.<epoch>: the jobs listed in released files are then acknowledged and only NEW
    failures count again. Returns the quarantine record, or None if the card may work."""
    me = card_tag(); key = me['card_uuid'] or me['card']; fails = {}
    for f in (out / 'fail').glob('*.json') if (out / 'fail').exists() else []:
        x = _read_json(f)
        if isinstance(x, dict) and ((me['card_uuid'] and x.get('card_uuid') == me['card_uuid']) or (not me['card_uuid'] and x.get('card') == me['card'])):
            fails.setdefault(f.name.rsplit('.', 2)[0], []).append(dict(kind=x.get('kind'), file=f.name))
    tag = f"{HOST}_{(me['card_uuid'] or 'gpu' + str(me['gpu'])).replace('/', '_')}"; acked = set()
    for r in out.glob(f'QUARANTINE_{tag}.released.*'):
        acked |= set((_read_json(r) or {}).get('jobs', {}))
    new = {j: v for j, v in fails.items() if j not in acked}
    q = out / f'QUARANTINE_{tag}'
    if q.exists():
        return _read_json(q) or dict(card=key)
    if len(new) >= cfg['jobs'].get('quarantine_jobs', 2):
        _link_json(q, dict(me, jobs=new, t=time.time(), note='card quarantined after failures of distinct jobs (GPU fault policy); release: rename this file to <name>.released.<epoch>'))
        return _read_json(q)
    return None


NONFINITE_KEYS = ('m', 'ec', 'S10', 'S11', 'S20', 's0', 's1', 'Sk', 'SkA')


def check_finite_output(arrs, name):
    """GPU fault policy item 3: a non-finite number in a result that must be finite is a failure of this attempt (on this
    card), never a published result. Rollout / reference records: m, ec, the low modes, s0, s1, Sk, SkA (S30 / S40 are NaN
    by design on lattices too small for them); hires records: every array."""
    bad = [k for k, v in arrs.items() if isinstance(v, np.ndarray) and v.dtype.kind == 'f' and (k in NONFINITE_KEYS or k.startswith(('m2_L', 'm4_L', 'ref_'))) and not np.isfinite(v).all()]
    if bad:
        raise RuntimeError(f'{name}: non-finite output in {bad} (GPU fault policy: counted as a failure of this card)')


def ready(out, j):
    if j['stage'] == 'truth':
        return truth_ready(out)
    return all(is_done(out, dict(id=d, file=f"pred/models/{d[len('train_'):]}/net.pt")) for d in j['deps'])


def owner_token(d, tries=3, wait=2.):
    """Token in the claim's owner.json; None only if it cannot be read in `tries` attempts (MINOR 3, r2c: one transient NFS
    read failure must not count as a lost claim)."""
    for i in range(tries):
        o = _read_json(d / 'owner.json')
        if o is not None:
            return o.get('token')
        if i + 1 < tries:
            time.sleep(wait)
    return None


def adopt_model(out, j, token, card, say):
    """Done marker for a model bundle that is already published (by an attempt that lost its claim after publishing, or
    that died before writing the marker): the bundle is verified (verify_model) and the marker is derived from the
    bundle itself, so marker, weights and selection record always describe the same attempt. An inconsistent bundle
    is a FATAL conflict (files kept)."""
    name = j['role']
    try:
        v = verify_model(out, name)
    except Exception as e:
        conflict(out, j, 'FATAL', reason=f'published model bundle is inconsistent: {e}'); say(f'FATAL conflict: {e}'); return False
    sel = json.loads((out / 'pred' / 'models' / name / 'selection.json').read_text()); b = _read_json(out / 'pred' / 'models' / name / 'bundle.json') or {}
    run = dict(job=j['id'], adopted=True, adopted_by=dict(host=HOST, token=token, card=card), published_by=dict(token=b.get('token'), host=b.get('host'), card=b.get('card'), card_uuid=b.get('card_uuid')),
               chosen=sel['chosen'], expansion=sel.get('expansion'), same_as_base=sel.get('same_as_base'))
    ok = make_done(out, j, dict(train_done_rec(run, v, b.get('token'), b.get('card')), card_uuid=b.get('card_uuid')), v['net_sha256'], say)
    if ok:
        say(f'adopted the published model bundle, chosen {sel["chosen"]}')
    return ok


def foreign_gpu_procs():
    """PIDs of compute processes of OTHER programs on this worker's card (S1 busy-card guard): nvidia-smi compute apps of
    the card CUDA_VISIBLE_DEVICES names (PCI-bus index; run_dstr.sh sets CUDA_DEVICE_ORDER=PCI_BUS_ID), minus this
    process. None if it cannot be determined (no CUDA, several / no devices named, nvidia-smi failure)."""
    g = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if DEV != 'cuda' or not g.isdigit():
        return None
    try:
        o = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader', '-i', g], capture_output=True, text=True, timeout=60)
        if o.returncode:
            return None
        return sorted({int(x) for x in o.stdout.split() if x.strip().isdigit()} - {os.getpid()})
    except Exception:
        return None


def est_cost(j, bench):
    """Expected GPU seconds (benchmark if present, else a size heuristic): ordering and stall thresholds only."""
    if bench:
        c = bench['jobs'].get(j['id'])
        if c:
            return c['hours'] * 3600
    if j['stage'] == 'train':
        return 6000.
    if j['stage'] == 'hires':
        return 2400.
    return j['blocks'] * j['chains'] * j['L'] ** 2 * (0.46 / (1320 * 128 ** 2) if j['stage'] == 'emu' else 0.017 / (1320 * 128 ** 2))


BENCH = [None]
IDLE = 4   # worker exit code: no job ready now (no CUDA context was created)


def worker(cfg, out, wait=True):
    """dxi.worker with this study's jobs: train -> hires / emu (when the model is trained) / small -> truth (after
    TRUTH_GO). Extension arms appear in the job list when their trigger decision is recorded (decide_ext). Returns 0
    nothing left for this card, 75 a job failed (caller restarts the process), 3 card unusable or - with cfg
    jobs.exclusive_card - another program computes on this card (checked before every claim; the launcher waits and
    retries), 4 no job is ready now (M4, r2c: checked BEFORE any CUDA call, so an idle worker never holds a context; the
    launcher waits briefly and restarts it), 1 FAILED present."""
    me = f'{HOST}_{os.getpid()}'; jc = cfg['jobs']; card = card_id()
    for s in ('jobs', 'done', 'fail', 'logs', 'ckpt', 'tmp', 'work'):
        (out / s).mkdir(exist_ok=True)
    say0 = lambda s: print(time.strftime('%F %T'), me, s, flush=True)
    order = {'train': 0, 'hires': 1, 'emu': 1, 'small': 1, 'truth': 2}
    while True:
        if (out / 'STOP').exists() or (out / 'DONE').exists():
            return 0
        locked = (out / 'LOCK.json').exists(); ext_ok = locked or decide_ext(cfg, out)   # no decision is written after the lock
        op = [j for j in jobs(cfg, out) if not is_done(out, j) and not exhausted(out, j, cfg) and card not in failed_cards(out, j) and not fatal(out, j)]
        if not op and ext_ok:
            return 0
        rd = [j for j in op if ready(out, j)]
        if (out / 'FAILED').exists():
            return 1
        if not rd:
            return IDLE
        q = quarantine_check(out, cfg)
        if q:
            say0(f"card {card} ({q.get('card_uuid')}) is QUARANTINED after failures of jobs {sorted(q.get('jobs', {}))}: no job claimed"); return QUARANTINED
        if jc.get('exclusive_card'):
            fp = foreign_gpu_procs()
            if fp:
                say0(f'card {card} is in use by other compute processes {fp}: no job claimed'); return 3
        try:
            gpu_preflight(cfg)
        except CardUnusable as e:
            say0(f'card unusable, no job claimed: {e}'); return 3
        for j in sorted(rd, key=lambda j: (order[j['stage']], -est_cost(j, BENCH[0]), j['id'])):
            token = uuid.uuid4().hex; d = claim(out, j, me, jc['stale_s'], token)
            if d is None:
                continue
            say = lambda s, j=j: print(time.strftime('%F %T'), me, j['id'], s, flush=True)
            if j['stage'] == 'train' and (is_done(out, j) or fatal(out, j)):
                release(d, token); continue
            if j['stage'] == 'train' and (out / 'pred' / 'models' / j['role']).exists():   # a published bundle without a done marker: adopt it (never retrain over it)
                adopt_model(out, j, token, card, say); release(d, token); continue
            if j['stage'] == 'train' and not ready(out, j):
                release(d, token); continue
            if j['stage'] != 'train' and (is_done(out, j) or ((out / j['file']).exists() and adopt(out, j, say)) or fatal(out, j)):
                release(d, token); continue
            stop, abort = threading.Event(), threading.Event(); prog = dict(block=0, N=j['blocks'])

            def progress(k, N):
                prog.update(block=k, N=N)

            def hb():
                miss = 0
                while not stop.wait(jc['heartbeat_s']):
                    try:
                        t = owner_token(d, tries=1)
                        if t is None:          # unreadable: tolerated up to jobs.owner_read_misses consecutive beats
                            miss += 1
                            if miss >= jc.get('owner_read_misses', 3):
                                abort.set(); return
                            continue
                        miss = 0
                        if t != token:         # another attempt owns the claim
                            abort.set(); return
                        beat(d, token, prog)
                    except OSError:
                        pass
            threading.Thread(target=hb, daemon=True).start(); t0 = time.time()
            say(f'start on {card} (failures so far on cards {sorted(failed_cards(out, j))})')
            try:
                if j['stage'] == 'train':
                    v, run = run_train(cfg, out, j, say, own=lambda: not abort.is_set() and owner_token(d) == token, who=dict(token=token, host=HOST, card=card, card_uuid=card_uuid()))
                    if v is None:
                        say('claim lost during training: nothing published by this attempt'); continue
                    if not run['published_by_this_attempt']:
                        say('another attempt published this model first: its bundle is the model'); adopt_model(out, j, token, card, say); continue
                    if make_done(out, j, dict(train_done_rec(run, v, token, card), card_uuid=card_uuid()), v['net_sha256'], say):
                        say(f'done in {time.time() - t0:.0f} s, chosen {run["chosen"]}')
                else:
                    arrs, run = run_hires(cfg, out, j) if j['stage'] == 'hires' else run_job(cfg, out, j, token, say, progress, abort)
                    check_finite_output(arrs, j['id']); run = dict(run, card_uuid=card_uuid())
                    if abort.is_set():
                        say('claim lost; result not published by this attempt'); continue
                    if finish(out, j, token, arrs, run, say):
                        say(f'done in {time.time() - t0:.0f} s')
            except Interrupted as e:
                say(f'stopped: {e}')
                continue
            except Exception:
                tb = traceback.format_exc(); say('FAILED\n' + tb); _fail(out, j, tb)
                return 75
            finally:
                stop.set(); release(d, token)
            break
        else:   # every ready job was claimed by another worker meanwhile
            return IDLE


# ------------------------------------------------------------------------------------------------ lock

def lock_code(cfg, cfg_src):
    code = h2h.shared_code() + [str(HERE / 'dstr.py'), str(Path(cfg_src).resolve()), str(FMODEL_PY)] + [str(x) for x in LIBS]
    if (HERE / 'PLAN.md').exists():   # the study plan is not part of the released code
        code.append(str(HERE / 'PLAN.md'))
    code += [str(resolve(cfg['contract']) / 'contract.json'), str(resolve(cfg['train']['recipe_ref']))]
    if (HERE / 'OUT_bench' / 'bench.json').exists():
        code.append(str(HERE / 'OUT_bench' / 'bench.json'))
    for e in cfg['existing'].values():
        for nc in e['nets'].values():
            p = resolve(nc['net']); code += [str(p), str(p.with_name(p.stem + '.manifest.json'))]
            if nc.get('selection'):   # I5 selection record (candidate rollout-validation scores of the reused nets)
                code.append(str(resolve(nc['selection'])))
    return sorted(set(code))


def plan_sha():
    """sha256 of the study plan, None where it is not present (it is not part of the released code)."""
    return lock.sha256(HERE / 'PLAN.md') if (HERE / 'PLAN.md').exists() else None


def base_files(cfg):
    return [f"pred/base_{b}_P{r['P']}_L{cfg['L']}.npz" for b in cfg.get('baselines', {}) for r in cfg['periods']]


def stage_baseline(cfg, out):
    """E10 same-information baselines (tier B: small-system runs of the drive itself, more than the emulators see).
    For each baseline set (sizes, sa_L): exactly dxi.stage_baseline restricted to those sizes - dxi.base_curves (L^-2
    rescaling of sa_L, two-term c2 + c3 L^-2 NNLS, crossover NNLS) and time-resolved FSS by proto.fss_t_predict on the
    per-chain arrays (a straight-line fit in log L, exact with two sizes). Reads pred/small_* only."""
    for b, bc in cfg.get('baselines', {}).items():
        for r in cfg['periods']:
            P = r['P']; S = {L: np.load(out / 'pred' / f'small_P{P}_L{L}.npz') for L in bc['sizes']}
            sm = {L: dict(m=S[L]['m'], ec=S[L]['ec']) for L in S}
            m2 = {L: (d['m'].astype(np.float64) ** 2).mean(1) for L, d in sm.items()}; ec = {L: d['ec'].astype(np.float64).mean(1) for L, d in sm.items()}
            Lt = cfg['L']; c = dxi.base_curves(m2, ec, Lt, bc['sa_L']); f = dxi.fss_t_predict(sm, Lt); c['fss_t'], c['fss_t_ec'] = f['m2'], f['ec']
            L0 = bc['sizes'][0]; dxi._savez(out, f'pred/base_{b}_P{P}_L{Lt}.npz', t=S[L0]['t'], T=S[L0]['T'], **c)
    print('baseline ok', flush=True)


def stage_lock(cfg, out, cfg_path, cfg_src):
    """One lock for everything predicted: nets, selection records and caches, extension decisions and extension arms,
    the criterion floor, the high-resolution criterion files, small-system runs, baselines and all driven rollouts."""
    if cfg.get('extension') and not decide_ext(cfg, out):
        raise RuntimeError('refusing to lock: extension decisions are not complete')
    fk = out / 'pred' / 'FAILED_KEYS.json'
    if not fk.exists():   # M3: the failed keys are fixed here and locked
        fl = failed_keys(cfg, out); fc = _fail_cards(out)
        _link_json(fk, dict(keys=fl, cards={i: sorted(fc.get(i, ())) for v in fl.values() for i in v}, note='keys dropped after a job exhausted its retries (dstr.failed_keys)'))
    J = jobs(cfg, out); req = [j['file'] for j in J if j['stage'] != 'truth'] + base_files(cfg)
    req += [f'pred/models/{n}/{f}' for n, _, _, ex in models(cfg, out) if not ex for f in ('net.manifest.json', 'selection.json', 'bundle.json')]
    for n, _, _, ex in models(cfg, out):
        if not ex:
            model_kernel(cfg, out, n)   # every trained model: consistent bundle, manifest and done record (F01), before anything is locked
    req += ['pred/FAILED_KEYS.json'] + [f'pred/ext/{k}.json' for k in keys(cfg, out) if cfg.get('extension') and k not in cfg['existing'] and not k.endswith(EXT)] + (['pred/criterion_floor.json'] if cfg.get('criterion_floor') else [])
    nets = {n: lock.sha256(out / f'pred/models/{n}/net.pt') if not ex else cfg['existing'][s]['nets'][str(k)]['sha256'] for n, s, k, ex in models(cfg, out)}
    note = json.dumps(dict(plan=cfg['plan'], plan_sha256=plan_sha(), net_sha256=nets, recipe_sha256={k: recipe_sha(cfg, k) for k in keys(cfg, out)}))
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], lock_code(cfg, cfg_src), cfg_path, ['truth/**'], note=note,
                         task_ledger=out.parent / 'LOCK_LEDGER_GLOBAL.txt', required=req)
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


# ------------------------------------------------------------------------------------------------ score

EM = 'E_m2_phase'   # phase-curve E^log: mean over record phases of |log <m2>_pred(phase) - log <m2>_ref(phase)| on the window-mean
                    # phase curves (dxi's 'E_m2'; the N8/N9/N11 definition, NOT the all-times E^log of the protocol table)


def _ren(d):
    """dxi key names -> this study's output names (E_m2 -> E_m2_phase, dE_m2 -> dE_m2_phase)."""
    return {(EM if k == 'E_m2' else 'd' + EM if k == 'dE_m2' else k): v for k, v in d.items()}


def _t975(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


def _fnum(x):
    try:
        x = float(x); return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def t_interval(v):
    """Seed-level mean and two-sided 95% t interval of values v (one per seed): dict(mean, sd, se, df, ci95, n); no
    interval with fewer than 2 finite values (identical values give the degenerate interval [mean, mean]); p: two-sided
    t test of mean 0."""
    v = np.asarray([np.nan if x is None else x for x in v], float); v = v[np.isfinite(v)]; n = len(v)
    o = dict(n=int(n), mean=_fnum(v.mean()) if n else None, sd=None, se=None, df=n - 1, ci95=None, p=None)
    if n > 1:
        from scipy import stats
        sd = float(v.std(ddof=1)); se = sd / math.sqrt(n); o.update(sd=sd, se=se)
        t = _t975(n - 1); o['ci95'] = [float(v.mean() - t * se), float(v.mean() + t * se)]   # zero spread: the interval is the point
        o['p'] = float(2 * stats.t.sf(abs(v.mean() / se), n - 1)) if se > 0 else (0. if v.mean() != 0 else 1.)   # two-sided, H0: mean 0
    return o


def spatial(d, R, w0, w, DT):
    """Window-mean coarse mode powers S_k (model / truth ratio, percentile interval) and mean over phases of
    |log S_k(model) - log S_k(truth)| (descriptive). d: the run's arrays; DT: the truth's {mode: (pt [n_phase], bs [n_phase, nb])}."""
    o = {}; cur = {}
    for k in MODES:
        if k not in d or not np.isfinite(d[k]).any():
            continue
        ph = phase_curves(R.t, d[k].astype(np.float64), R.p, R.W); cur[k] = (ph @ w0.T, ph @ w.T)
        if DT is None:
            continue
        (a0, ab), (t0, tb) = cur[k], DT[k]
        with np.errstate(all='ignore'):
            o[k] = dict(window_ratio=ci(a0.mean(0)[0] / t0.mean(0)[0], ab.mean(0) / tb.mean(0)),
                        E_log=ci(np.abs(np.log(a0[:, 0]) - np.log(t0[:, 0])).mean(), np.abs(np.log(ab) - np.log(tb)).mean(0), 'pc'))
    return o, cur


def common_seeds(cfg, ks, rep=None):
    """Seeds shared by every key of ks (and, with rep, for which every unit exists): the pairing set of a contrast."""
    s = sorted(set.intersection(*[set(seeds_of(cfg, k)) for k in ks]))
    return [x for x in s if rep is None or all(f'{k}_s{x}' in rep for k in ks)]


def score_P(cfg, P, Lk, out):
    p = proto_of(cfg, P); L = cfg['L']; th = cfg['contrasts']
    dT = dict(np.load(out / f'truth/truth_P{P}_L{L}.npz')); RT = Run(dT, p, L, ('truth', P, L), cfg); qt, bt = quant(RT, RT.w0), quant(RT, RT.w)
    _, DT = spatial(dT, RT, RT.w0, RT.w, None)
    h = noise_half(RT, dict(iR=None, im=None), cfg, ('floor', P, L)); xi_t = qt['xi'][:, 0]
    im = int(np.nanargmax(xi_t)) if np.isfinite(xi_t).any() else None
    o = dict(protocol=p, metric_note=f'{EM} = mean over record phases of |log <m2>_pred - log <m2>_ref| on the window-mean phase curves (N8/N9/N11 definition); '
                                     'it is not the all-times E^log of the protocol table',
             truth=dict(m2w=ci(qt['m2w'][0], bt['m2w']), A=ci(qt['A'][0], bt['A']), stationarity=dxi.stationarity(RT, cfg, ('truth', P, L)),
                        xi_max=dxi._f(xi_t[im]) if im is not None else None, xi_max_phase=im),
             noise_half_split=_ren(h['half_split']), units={}, contrasts={})
    rep = {}
    for name, st, seed, ex in eval_models(cfg, out):
        d = Lk.npz(f'pred/{name}_P{P}_L{L}.npz'); R = Run(d, p, L, (name, P, L), cfg); q, b = quant(R, R.w0), quant(R, R.w)
        pt, bs = errs(q, qt), errs(b, bt); u0 = err_ci(pt, bs, 0.); nf = floor_of(h, R.B); fm = multiples(u0, nf['floor']); u = _ren(u0)
        u['abs_r'] = ci(abs(pt['r'][0]), np.abs(bs['r']), 'pc')
        u['stationarity'] = dxi.stationarity(R, cfg, (name, P, L)); u['noise_floor'] = _ren(nf['floor'])
        u['floor_multiples'] = _ren(fm); u['spatial'], _ = spatial(d, R, R.w0, R.w, DT)
        with np.errstate(all='ignore'):
            u['xi_ratio_at_truth_max'] = ci(q['xi'][im, 0] / qt['xi'][im, 0], b['xi'][im] / bt['xi'][im]) if im is not None else None
        el = unit_eligibility(o['truth']['stationarity'], u['stationarity'])
        u.update(key=st, struct=struct_key(cfg, st), seed=seed, existing=ex, scored=el['eligible'], **el)
        o['units'][name] = u; rep[name] = {'abs_r': (abs(pt['r'][0]), np.abs(bs['r'])), EM: (pt['E_m2'][0], bs['E_m2']), 'scored': u['scored'], 'eligible': el['eligible'],
                                           'r': (pt['r'][0], bs['r']), 'floor': nf['floor'], 'n': R.B}
        del d, R
    o['baselines'] = {}
    if cfg.get('baselines'):   # E10: same-information small-system extrapolations, paired with the models of the same information
        S = {Ls: Run(Lk.npz(f'pred/small_P{P}_L{Ls}.npz'), p, Ls, ('small', P, Ls), cfg) for Ls in cfg['small_sizes']}
        for bn, bc in cfg['baselines'].items():
            mods = {n: dict(E_m2=rep[n][EM], r=rep[n]['r'], floor=rep[n]['floor'], n=rep[n]['n']) for n, k, _, _ in eval_models(cfg, out) if k in bc['compare']}
            bb = dxi.base_block({Ls: S[Ls] for Ls in bc['sizes']}, RT, qt, bt, Lk.npz(f'pred/base_{bn}_P{P}_L{L}.npz'), L, dict(cfg, sa_L=bc['sa_L']), (bn, P, L), mods, h)
            for n in dxi.BASE:
                x = _ren(bb[n]); x['ratio_to_truth_noise'] = _ren(x['ratio_to_truth_noise']); x['paired'] = {m: _ren(v) for m, v in x['paired'].items()}; bb[n] = x
            o['baselines'][bn] = dict(sizes=bc['sizes'], sa_L=bc['sa_L'], compare=bc['compare'], **bb)
    fams = [(f, cn, c['terms'], c['text']) for f in ('primary', 'secondary', 'reused', 'e10', 'e6', 'matched', 'confirm', 'pairs') if f in th for cn, c in th[f].items()]
    fams += [('ext', f'{k}_minus_base', {k: 1, base_key(k): -1}, f'{k} minus {base_key(k)} (extension arm; seeds whose selected checkpoint changed)') for k in keys(cfg, out) if k.endswith(EXT)]
    for fam, cn, terms, text in fams:
        cs = common_seeds(cfg, list(terms), rep)
        o['contrasts'][cn] = {X: contrast(rep, terms, cs, X) for X in th['metrics']}
        o['contrasts'][cn].update(text=text, family=fam, seeds=cs)
    return o


def unit_eligibility(ref_st, model_st):
    """MINOR 8 (r2c): both-sides eligibility of a unit with studies/driven_addons/eligibility.py's rule (imported):
    eligible = reference AND model periodic-stationary on the window; class steady_state / finite_window; failed sides
    (reference first) and the failed checks of each side, read with eligibility._st."""
    rok, rbad, _ = eligibility._st(ref_st); mok, mbad, _ = eligibility._st(model_st); sides = ([] if rok else ['reference']) + ([] if mok else ['model'])
    return dict(eligible=not sides, failed_sides=sides, reference_failed_checks=rbad, model_failed_checks=mbad, **{'class': STEADY if not sides else FINITE})


def contrast(rep, terms, seeds, X):
    """Linear contrast sum_k c_k X(key k) per model seed (pairing = same seed number) over `seeds` (the seeds every key of
    the contrast has), on the shared truth replicates (each model's chains resampled independently). Per seed: point and
    'pc' interval. Two aggregates (MINOR 8, r2c):
      steady_state  the seeds whose units are ALL both-sides eligible (eligibility.py: reference and model periodic-
                    stationary on the window) - the only aggregate for steady-state claims;
      all_units     every seed (class 'includes_finite_window' if any unit is not eligible: a finite-time-window diagnostic).
    Each: bootstrap 'pc' interval of the seed mean (chain sampling only, conditional on the trained models) and the
    seed-level t interval (df = n_seeds - 1; training variability) with its two-sided p. 'mean' = all_units (kept name)."""
    per = {}; pts = []; bss = []; ok_seeds = []
    for s in seeds:
        pt = sum(c * rep[f'{st}_s{s}'][X][0] for st, c in terms.items()); bs = sum(c * rep[f'{st}_s{s}'][X][1] for st, c in terms.items())
        el = all(rep[f'{st}_s{s}']['eligible'] for st in terms)
        per[str(s)] = dict(ci(pt, bs, 'pc'), eligible=el); pts.append(pt); bss.append(bs)
        if el:
            ok_seeds.append(len(pts) - 1)

    def agg(ix, cls):
        if not ix:
            return None
        P_ = np.array([pts[i] for i in ix]); Bs = np.mean([bss[i] for i in ix], 0); r = dict(boot=ci(P_.mean(), Bs, 'pc'), n_seeds=len(ix), seeds=[seeds[i] for i in ix],
                                                                                             sign_consistent=bool(np.all(P_ > 0) or np.all(P_ < 0)), **{'class': cls})
        if not np.all(np.isfinite(P_)):   # e.g. a reference loop area of 0 leaves r undefined
            r['undefined'] = True; return r
        t = t_interval(P_)
        if t['se'] is not None:
            r['seed_t'] = dict(point=t['mean'], se=t['se'], df=t['df'], ci95=t['ci95'], p=t['p'])
        return r
    allc = agg(list(range(len(seeds))), STEADY if len(ok_seeds) == len(seeds) else 'includes_finite_window')
    return dict(per_seed=per, mean=allc, all_units=allc, steady_state=agg(ok_seeds, STEADY), seeds=list(seeds), n_eligible_seeds=len(ok_seeds))


def stage_score(cfg, out):
    v = lock.verify(out / 'LOCK.json', out); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:800]} truth manifest {tmf}')
    Lk = lock.Locked(out / 'LOCK.json', out)
    res = dict(plan=cfg['plan'], lock=v, truth_manifest=tmf, binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'],
               scorer_sha256=lock.sha256(HERE / 'dstr.py'), plan_sha256=plan_sha()),
               net_sha256=json.loads(Lk.rec['note'])['net_sha256'], nboot=cfg['nboot'], seeds={k: seeds_of(cfg, k) for k in keys(cfg, out)}, P={})
    for r in cfg['periods']:
        t0 = time.time(); res['P'][str(r['P'])] = score_P(cfg, r['P'], Lk, out); print(f"scored P={r['P']} in {time.time() - t0:.0f} s", flush=True)
    res['criterion_floor'] = Lk.json('pred/criterion_floor.json') if cfg.get('criterion_floor') else None
    res['extension'] = {k: Lk.json(f'pred/ext/{k}.json') for k in keys(cfg) if cfg.get('extension') and k not in cfg['existing']}
    res['selection'] = selection_table(cfg, Lk, out)
    res['selection_summary'] = selection_summary(cfg, res)
    res['stationarity_summary'] = stationarity_summary(cfg, res, out)
    res['criterion_ranking'] = criterion_ranking(cfg, res) if cfg.get('criterion_ranking') else None
    res['selection_rule'] = selection_rule(cfg, res) if cfg.get('selection_rule') else None
    res['selection_rule_finite_window'] = selection_rule(cfg, res, eligible_only=False) if cfg.get('selection_rule') else None
    res['primary_family'] = primary_family(cfg, res) if cfg.get('primary_family') else None
    res['confirmation_candidates'] = confirm_candidates(cfg, res)[0] if cfg.get('confirmation') and res['selection_rule'] else None
    res['failed_keys'] = Lk.json('pred/FAILED_KEYS.json') if 'pred/FAILED_KEYS.json' in Lk.rec['predictions'] else None
    res['stage'] = cfg.get('stage')
    (out / 'selection_scores.json').write_text(json.dumps(dict(models=res['selection'], summary=res['selection_summary'], floor=res['criterion_floor'], extension=res['extension']), indent=1))
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    (out / 'score.md').write_text(report(res, cfg)); print('score ok', flush=True)
    return res


def selection_table(cfg, Lk, out):
    """Selection record of EVERY model: each candidate (base grid + edge expansion [+ extension]) with lr, iters, flags,
    validation NLL and rollout-validation score (per-entry E_U4 / E_m2); the chosen checkpoint, its score, whether it is
    the candidate minimum, its FINAL edge flags, the last decrement of its held-out NLL curve (S5: training-budget
    diagnostics) and its high-resolution contract-only score (S3; an extension model that kept the base checkpoint
    carries the base model's). New models: the locked pred/models/<model>/selection.json; reused AR4-RF5: the I5 selection
    record (locked as code). criterion_sizes: the sizes the frozen criterion is computed on (L <= 24, except the E10 arm:
    L = 16 only, not comparable)."""
    rows = {}; hs = (cfg.get('hires') or {}).get('sizes')
    for name, key, seed, ex in models(cfg, out):
        sel = json.loads(resolve(cfg['existing'][key]['nets'][str(seed)]['selection']).read_text()) if ex else Lk.json(f'pred/models/{name}/selection.json')
        roll = sel.get('rollout_val') or {}; ch = sel['chosen']['name']; cands = []
        for c in sel['candidates']:
            n = c.get('name') or f"cand_lr{c['lr']:g}_it{int(c['iters'])}"; r = roll.get(n, {})
            cands.append(dict(name=n, lr=c['lr'], iters=c['iters'], expansion=bool(c.get('expansion')), extension=bool(c.get('extension')), val_nll=c['val_nll'],
                              score=r.get('score'), detail=r.get('detail')))
        sc = [c['score'] for c in cands if c['score'] is not None]; chs = roll.get(ch, {}).get('score')
        cc = [c for c in sel['candidates'] if (c.get('name') or f"cand_lr{c['lr']:g}_it{int(c['iters'])}") == ch][0]; vc = cc.get('val_curve') or []
        same = bool(sel.get('same_as_base')); hn = f'{base_key(key)}_s{seed}' if same else name; hi = None
        if hs and f'pred/hires_{hn}.npz' in Lk.rec['predictions']:
            d = Lk.npz(f'pred/hires_{hn}.npz'); hi = hires_score(d, hs); own = [L for L in train_sizes_of(cfg, key) if L in hs]
            hi['score_own_sizes'] = hires_score(d, own)['score'] if own else None; hi['from'] = hn
        rows[name] = dict(key=key, struct=struct_key(cfg, key), seed=seed, reused=ex, criterion=sel.get('criterion'), criterion_sizes=train_sizes_of(cfg, key),
                          train_on_quench=train_on_quench_of(cfg, key), chosen=ch, chosen_lr=sel['chosen']['lr'], chosen_iters=sel['chosen']['iters'],
                          chosen_score=chs, chosen_detail=roll.get(ch, {}).get('detail'), chosen_is_min=bool(sc) and chs == min(sc), chosen_val_nll=sel['chosen']['val_nll'],
                          edge_flags=dict(initial=sel.get('edge_flags_initial'), expansion=sel.get('expansion'), final=sel.get('edge_flags_final')),
                          edge_flags_final=sel.get('edge_flags_final'), last_val_nll_decrement=_fnum(vc[-2][1] - vc[-1][1]) if len(vc) > 1 else None,
                          last_val_nll_step=[vc[-2][0], vc[-1][0]] if len(vc) > 1 else None, same_as_base=same, extended_from=sel.get('extended_from'), hires=hi, candidates=cands)
    return rows


def selection_summary(cfg, res):
    """Per key: seed mean and seed SD of the selected checkpoints' frozen-criterion score and of the high-resolution score,
    the criterion's contract-only noise floor (mean, SD) for the key's size set, at_floor (seed mean <= floor mean +
    k SD_floor: an exact model's score level), the number of seeds ending on each final edge flag, the mean last
    decrement of the held-out NLL, and the extension trigger."""
    S = res['selection']; fl = (res.get('criterion_floor') or {}).get('sets', {}); k_ = (cfg.get('selection_rule') or {}).get('k_floor', 2.0); out = {}
    for key in sorted({r['key'] for r in S.values()}, key=lambda k: list(S).index(next(n for n in S if S[n]['key'] == k))):
        rows = [r for r in S.values() if r['key'] == key]; sc = np.array([r['chosen_score'] for r in rows], float)
        hi = np.array([np.nan if not r['hires'] else r['hires']['score'] for r in rows], float); f = fl.get('_'.join(map(str, rows[0]['criterion_sizes'])))
        flags = {}
        for r in rows:
            for x in r['edge_flags_final'] or []:
                flags[x] = flags.get(x, 0) + 1
        dec = [r['last_val_nll_decrement'] for r in rows if r['last_val_nll_decrement'] is not None]
        out[key] = dict(n_seeds=len(rows), seeds=[r['seed'] for r in rows], criterion_sizes=rows[0]['criterion_sizes'], score_mean=_fnum(sc.mean()),
                        score_sd=_fnum(sc.std(ddof=1)) if len(sc) > 1 else None, floor_mean=f and f['mean'], floor_sd=f and f['sd'],
                        at_floor=bool(f and sc.mean() <= f['mean'] + k_ * f['sd']) if f else None,
                        hires_mean=_fnum(np.nanmean(hi)) if np.isfinite(hi).any() else None, hires_sd=_fnum(np.nanstd(hi, ddof=1)) if np.isfinite(hi).sum() > 1 else None,
                        final_edge_flag_counts=flags, n_iters_max=flags.get('iters_max', 0), last_val_nll_decrement_mean=_fnum(np.mean(dec)) if dec else None,
                        chosen=[r['chosen'] for r in rows], extension=(res.get('extension') or {}).get(key))
    return out


def stationarity_summary(cfg, res, out):
    """Per period: the reference's periodic stationarity and, per key, the number of seeds with it established."""
    o = {}
    for Ps, rp in res['P'].items():
        o[Ps] = dict(truth=bool(rp['truth']['stationarity']['passed']),
                     keys={k: [int(sum(u['stationarity']['passed'] for u in rp['units'].values() if u['key'] == k)), int(sum(1 for u in rp['units'].values() if u['key'] == k))]
                           for k in keys(cfg, out) if any(u['key'] == k for u in rp['units'].values())})
    return o


def _spearman(a, b):
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return dict(rho=_fnum(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() > 2 else None, n=int(ok.sum()))


def _unit_vals(res, Ps, key, X, seeds, eligible_only=False):
    """Unit point estimates of X for key at period Ps over seeds; with eligible_only, NaN for a unit that is not both-sides
    eligible (MINOR 8)."""
    u = res['P'][Ps]['units']; g = lambda n: u[n][X]['point'] if (u[n][X]['point'] is not None and (not eligible_only or u[n].get('eligible'))) else np.nan
    return [g(f'{key}_s{s}') for s in seeds]


def _crit_vals(S, key, seeds, crit):
    return [np.nan if (crit == 'hires' and not S[f'{key}_s{s}']['hires']) else (S[f'{key}_s{s}']['hires']['score'] if crit == 'hires' else S[f'{key}_s{s}']['chosen_score']) for s in seeds]


def available(res, sts, K):
    """Structures whose (cell) key has units in every period (a failed key, M3, has none)."""
    return [st for st in sts if all(any(u['key'] == K(st) for u in rp['units'].values()) for rp in res['P'].values())]


def eligible_periods(res):
    """Periods whose reference is periodic-stationary: only these carry steady-state evidence."""
    return [Ps for Ps, rp in res['P'].items() if rp['truth']['stationarity']['passed']]


def criterion_ranking(cfg, res):
    """Internal (PROGRESS.md 2026-11-27): does a contract-only small-system criterion rank the structures like the driven
    L = 128 errors? Per structure: criterion = mean over ITS seeds (all 6, M1) of the selected checkpoint's score
    ('selection': the frozen rollout-validation score, L <= 24; 'hires': the high-resolution contract-only score, recorded
    only); driven = mean over its seeds of the unit point estimates of |r| and E_m2_phase at each P. For every structure
    subset of cfg criterion_ranking.subsets (all; the AR4 set) and every (P, metric): Spearman rho over the structures, the
    two argmins and whether they coincide, and the per-seed rho on the seeds every structure of the subset has.
    Two readings (MINOR 8): 'P' = steady state (both-sides-eligible units only; periods whose reference is not stationary
    have no steady-state value), 'P_all_units' = every unit (finite-window values included, flagged). Variants: the AR4-RF5
    cell is the retrain control (primary) and, alongside, the reused I5 nets. Failed keys (M3) are left out and listed.
    NOTE: each selected score is the minimum over that model's candidates on the same validation chains (optimistic by
    the same step for every structure)."""
    cr = cfg['criterion_ranking']; S = res['selection']; out = {}
    for var, cell in (('retrain', cr['ar4rf5_cell']), ('reused', cr['ar4rf5_alongside'])):
        K = lambda st: cell if st == 'AR4-RF5' else st; out[var] = dict(cell=cell, by={})
        for crit in ('selection', 'hires'):
            if crit == 'hires' and not any(r['hires'] for r in S.values()):
                continue
            o = {}
            for sn, sts0 in cr['subsets'].items():
                sts = available(res, sts0, K)
                cm = {st: _fnum(np.nanmean(_crit_vals(S, K(st), seeds_of(cfg, K(st)), crit))) for st in sts}; cs = common_seeds(cfg, [K(st) for st in sts]) if sts else []
                q = dict(structures=sts, left_out=[st for st in sts0 if st not in sts], criterion_seed_mean=cm,
                         criterion_argmin=min(cm, key=lambda st: math.inf if cm[st] is None else cm[st]) if cm else None, per_seed_seeds=cs, P={}, P_all_units={})
                for el, dest in ((True, 'P'), (False, 'P_all_units')):
                    for Ps in res['P']:
                        q[dest][Ps] = {}
                        for X in cr['metrics']:
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore')
                                dm = {st: _fnum(np.nanmean(_unit_vals(res, Ps, K(st), X, seeds_of(cfg, K(st)), el))) for st in sts}
                            fin = {st: v for st, v in dm.items() if v is not None}; am = min(fin, key=fin.get) if fin else None
                            q[dest][Ps][X] = dict(spearman=_spearman([np.nan if cm[st] is None else cm[st] for st in sts], [np.nan if dm[st] is None else dm[st] for st in sts]),
                                                  driven_seed_mean=dm, driven_argmin=am, argmin_coincides=am == q['criterion_argmin'],
                                                  per_seed_rho={str(s): _spearman([_crit_vals(S, K(st), [s], crit)[0] for st in sts], [_unit_vals(res, Ps, K(st), X, [s], el)[0] for st in sts])['rho'] for s in cs},
                                                  **{'class': STEADY if el else 'includes_finite_window'})
                o[sn] = q
            out[var]['by'][crit] = o
    return out


def complexity(cfg, st):
    """Simplicity order of the internal rule: smallest RF first, then H1 before H2, then fewer output stages."""
    s = cfg['structures'][st]; return (s['rf'], s['hist'], s['ar'])


def selection_rule(cfg, res, eligible_only=True):
    """The numeric internal structure rule of PROGRESS.md ('2026-11-27 audit result and numeric form of the internal selection rule'), written out as
    a CLOSED decision function (M2, r2c): it returns one structure F0 and the branch that produced it, for every outcome.
    Candidates: cfg selection_rule.structures that are not failed (M3); the AR4-RF5 cell is the retrain control.
    Criterion c: the frozen small-system rollout-validation score of the selected checkpoints (the rule); the same
    computation with the high-resolution contract-only score is reported alongside ('hires', not the rule).
      tied set T  m_s = seed mean of c over the structure's seeds (6 for every candidate, M1), best b = argmin m_s; s is
                  TIED with b iff m_s - m_b <= k sqrt(sig_s^2/n_s + sig_b^2/n_b), k = k_floor (2), sig = max(SD_floor,
                  seed SD) (the floor-only reading is reported too). Small-system data only.
      evidence    steady-state only (MINOR 8): periods P_el whose reference is periodic-stationary; within a period the
                  seeds whose two units are both-sides eligible. Paired differences d_i, two-sided 95% t interval (df =
                  n - 1; 5 with all six seeds). Finite-window values are not used (the same rule on all units is reported
                  as 'finite_window_included', for information).
      loop        candidates for S, in simplicity order (smallest RF, H1 before H2, AR1 before AR4) over T:
        step 2    R(S) = {C more complex than S: the seed-mean d = X(C) - X(S) < 0 for X in (|r|, E_m2_phase) at EVERY period
                  of P_el (every such d defined), and the E_m2_phase interval lies below 0 at >= min_excl_P periods};
                  requires |P_el| >= min_excl_P. C need not be in T.
        if R(S)   F0 = the member of R(S) with the smallest steady-state E_m2_phase seed mean averaged over P_el (ties: the
                  simpler one); branch 'replace' (flag replacement_outside_tied_set if F0 is not in T; all of R(S) listed).
        step 1    else: S is accepted iff no other remaining tied structure O is SIGNIFICANTLY better, i.e. no (O, P in
                  P_el, X) whose interval of d = X(S) - X(O) lies entirely above 0 (undefined comparisons are listed and
                  do not count). Accepted -> F0 = S, branch 'accept'.
        else      S is dropped and the loop continues with the next-simplest tied structure (branch 'accept_after_drop'
                  or 'replace_after_drop' when it ends). The last remaining tied structure has no competitor, so the loop
                  always ends.
      no steady-state evidence (P_el empty): F0 = the simplest tied structure, branch 'no_steady_state_evidence'.
    Extension arms (S5) are reported alongside only and never enter the rule (per key: trigger and number of seeds whose
    selected checkpoint the extension changed). The decision is a fixed function of the locked predictions and the
    reference; what is done with F0 (confirmation stage, final re-run) is fixed in PLAN §3.10 / §5.2."""
    sr = cfg['selection_rule']; S = res['selection']; cell = sr['ar4rf5_cell']; K = lambda st: cell if st == 'AR4-RF5' else st
    sts = available(res, sr['structures'], K); Pel = eligible_periods(res) if eligible_only else list(res['P'])
    fl = ((res.get('criterion_floor') or {}).get('sets', {}).get('_'.join(map(str, cfg['train']['train_sizes']))) or {}).get('sd')
    out = dict(cell=cell, floor_sd=fl, eligible_periods=Pel, left_out=[st for st in sr['structures'] if st not in sts], **{'class': STEADY if eligible_only else 'includes_finite_window'}, by={})
    ext = {}
    for st in sts:
        k = K(st); e = ((res.get('selection_summary') or {}).get(k) or {}).get('extension') or {}
        ch = [r for r in S.values() if r['key'] == k + EXT and not r['same_as_base']]
        ext[st] = dict(triggered=e.get('triggered'), n_seeds_changed_by_extension=len(ch))

    def paired(a, b, Ps, X):
        cs = common_seeds(cfg, [K(a), K(b)]); d = np.array(_unit_vals(res, Ps, K(a), X, cs, eligible_only)) - np.array(_unit_vals(res, Ps, K(b), X, cs, eligible_only))
        return dict(t_interval(d), seeds=[s for s, x in zip(cs, d) if np.isfinite(x)])

    def comp_E(st):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            v = [np.nanmean(_unit_vals(res, Ps, K(st), sr['test_metric'], seeds_of(cfg, K(st)), eligible_only)) for Ps in Pel]
        return _fnum(np.mean(v)) if v and np.all(np.isfinite(v)) else None
    for crit in ('selection', 'hires'):
        if crit == 'hires' and not any(r['hires'] for r in S.values()):
            continue
        st_ = {}
        for st in sts:
            v = np.array(_crit_vals(S, K(st), seeds_of(cfg, K(st)), crit), float); st_[st] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0., n=len(v))
        b = min(sts, key=lambda st: st_[st]['mean']); f = (fl or 0.) if crit == 'selection' else 0.; tied = {}

        def is_tied(st, with_sd):
            sg = lambda x: max(f, st_[x]['sd']) if with_sd else f
            return bool(st_[st]['mean'] - st_[b]['mean'] <= sr['k_floor'] * math.sqrt(sg(st) ** 2 / st_[st]['n'] + sg(b) ** 2 / st_[b]['n']))
        for st in sts:
            tied[st] = dict(delta=st_[st]['mean'] - st_[b]['mean'], tied=is_tied(st, True), tied_floor_only=is_tied(st, False) if crit == 'selection' and fl else None,
                            composite_E_m2_phase=comp_E(st), extension=ext[st], **st_[st])
        T = sorted([st for st in sts if tied[st]['tied']], key=lambda st: (complexity(cfg, st), st)); path = []; decision = None; remaining = list(T)
        if not Pel:
            decision = dict(F0=T[0], branch='no_steady_state_evidence', S=T[0])
        while decision is None:
            star = remaining[0]; s2 = {}
            for C in [st for st in sts if complexity(cfg, st) > complexity(cfg, star)]:
                d = {f'P{Ps}|{X}': paired(C, star, Ps, X) for Ps in Pel for X in sr['metrics']}
                fav = all(v['mean'] is not None and v['mean'] < 0 for v in d.values())
                ne = sum(1 for Ps in Pel if d[f'P{Ps}|{sr["test_metric"]}']['ci95'] and d[f'P{Ps}|{sr["test_metric"]}']['ci95'][1] < 0)
                s2[C] = dict(diffs=d, favourable_everywhere=bool(fav), n_P_interval_excludes_0=int(ne),
                             replacement_candidate=bool(fav and ne >= sr['min_excl_P'] and len(Pel) >= sr['min_excl_P']), in_tied_set=C in T)
            Rs = [C for C, v in s2.items() if v['replacement_candidate']]; s1 = {}; worse = []; undefined = []
            for O in [st for st in remaining if st != star]:
                s1[O] = {}
                for Ps in Pel:
                    for X in sr['metrics']:
                        t = paired(star, O, Ps, X); sig = bool(t['ci95'] and t['ci95'][0] > 0); s1[O][f'P{Ps}|{X}'] = dict(t, significantly_worse=sig, not_worse=None if not t['ci95'] else not sig)
                        if sig:
                            worse.append(f'{O}|P{Ps}|{X}')
                        if not t['ci95']:
                            undefined.append(f'{O}|P{Ps}|{X}')
            path.append(dict(S=star, step2=s2, replacement_candidates=Rs, step1=dict(others=s1, significantly_worse_than=worse, undefined=undefined, holds=not worse)))
            drop = '_after_drop' if len(path) > 1 else ''
            if Rs:
                F0 = min(Rs, key=lambda C: (math.inf if comp_E(C) is None else comp_E(C), complexity(cfg, C), C))
                decision = dict(F0=F0, branch='replace' + drop, S=star, replacement_candidates=Rs, replacement_outside_tied_set=F0 not in T)
            elif not worse:
                decision = dict(F0=star, branch='accept' + drop, S=star)
            else:
                remaining = remaining[1:]
        fin = path[-1] if path else dict(S=T[0], step2={}, replacement_candidates=[], step1=dict(others={}, holds=True, significantly_worse_than=[], undefined=[]))
        out['by'][crit] = dict(best=b, structures=tied, tied_set=T, tied_set_floor_only=[st for st in sts if tied[st]['tied_floor_only']] if crit == 'selection' and fl else None,
                               simplest_tied=T[0], dropped=[p['S'] for p in path[:-1]], path=path, decision=decision,
                               step1=fin['step1'], step2=fin['step2'], replacement_candidates=fin['replacement_candidates'],
                               note=('the rule' if crit == 'selection' else 'alongside reading with the high-resolution criterion, not the rule'))
    return out


def _c(c, d=3):
    if not c or c.get('point') is None:
        return '-'
    return f"{c['point']:.{d}f}" + (f" [{c['ci95'][0]:.{d}f}, {c['ci95'][1]:.{d}f}]" if c.get('ci95') else '')


def _n(x, d=4):
    return '-' if x is None else f'{x:.{d}f}'


def _ti(t, d=3):
    return '-' if not t or t.get('mean') is None else f"{t['mean']:.{d}f}" + (f" [{t['ci95'][0]:.{d}f}, {t['ci95'][1]:.{d}f}]" if t.get('ci95') else '') + f" (df {t['df']})"


def report(res, cfg):
    L = [f"# N13 drive_structure score ({res['plan']})", '', f"lock {res['binding']['lock_sha256'][:16]}, truth manifest {res['binding']['truth_manifest_sha256'][:16]}, nboot {res['nboot']}", '',
         f'{EM}: phase-curve E^log (mean over record phases of |log m2_pred - log m2_ref| on window-mean phase curves; not the all-times E^log of the protocol table).', '']
    S = res.get('selection') or {}; SS = res.get('selection_summary') or {}; F = (res.get('criterion_floor') or {}).get('sets', {})
    if S:
        L += ['## Selection per model (frozen criterion: rollout validation on the contract validation chains)', '',
              '| model | criterion sizes | quench | chosen | score | min | n cand | final edge flags | last val-NLL decrement | hires score |', '|---|---|---|---|---|---|---|---|---|---|']
        for n, r in S.items():
            L.append(f"| {n} | {r['criterion_sizes']} | {r['train_on_quench']} | {r['chosen']}{' (= base)' if r['same_as_base'] else ''} | {_n(r['chosen_score'])} | {r['chosen_is_min']} | {len(r['candidates'])} | "
                     f"{r['edge_flags_final']} | {'-' if r['last_val_nll_decrement'] is None else format(r['last_val_nll_decrement'], '.2e')} | {_n(r['hires'] and r['hires']['score'])} |")
        L += ['', '## Selection per key', '', 'criterion noise floor (contract only): ' + '; '.join(f"sizes {v['sizes']}: mean {v['mean']:.4f}, SD {v['sd']:.4f}" for v in F.values()), '',
              '| key | seeds | score mean | seed SD | at floor | hires mean | hires SD | seeds on iters_max | mean last val-NLL decrement | extension queued |', '|---|---|---|---|---|---|---|---|---|---|']
        for k, v in SS.items():
            e = v.get('extension')
            L.append(f"| {k} | {v['n_seeds']} | {_n(v['score_mean'])} | {_n(v['score_sd'])} | {v['at_floor']} | {_n(v['hires_mean'])} | {_n(v['hires_sd'])} | {v['n_iters_max']} | "
                     f"{'-' if v['last_val_nll_decrement_mean'] is None else format(v['last_val_nll_decrement_mean'], '.2e')} | {'-' if not e else e['triggered']} |")
        L.append('')
    st_line = lambda: ['periodic stationarity established (seeds passed / seeds), reference in brackets: ' + '; '.join(
        f"P{Ps} [{v['truth']}] " + ', '.join(f'{k} {a}/{b}' for k, (a, b) in v['keys'].items()) for Ps, v in (res.get('stationarity_summary') or {}).items()), '']
    for tag, SR in (('steady state: the rule', res.get('selection_rule')), ('finite-window units included: information only', res.get('selection_rule_finite_window'))):
        if not SR:
            continue
        for crit, o in SR['by'].items():
            Pel = SR['eligible_periods']; dec = o['decision']
            L += [f"## Internal structure rule, criterion '{crit}', {tag} ({o['note']})", '',
                  f"DECISION: F0 = {dec['F0']} (branch {dec['branch']}" + (f"; replacement candidates {dec['replacement_candidates']}, outside tied set: {dec['replacement_outside_tied_set']}" if dec.get('replacement_candidates') else '') + ')',
                  f"periods used: {Pel or 'none'} (reference stationary{'' if SR['class'] == STEADY else '; here every period'}); left out (failed keys): {SR['left_out'] or 'none'}",
                  f"best {o['best']}; tied set {o['tied_set']}" + (f"; floor-only reading {o['tied_set_floor_only']}" if o['tied_set_floor_only'] is not None else '') + f"; simplest tied {o['simplest_tied']}; dropped in order: {o['dropped'] or 'none'}", '']
            L += ['| structure | n | criterion mean | seed SD | delta to best | tied | tied (floor only) | composite E_m2_phase | extension triggered | seeds changed by extension |', '|---|---|---|---|---|---|---|---|---|---|']
            L += [f"| {st} | {v['n']} | {_n(v['mean'])} | {_n(v['sd'])} | {_n(v['delta'])} | {v['tied']} | {v['tied_floor_only']} | {_n(v['composite_E_m2_phase'])} | {v['extension']['triggered']} | {v['extension']['n_seeds_changed_by_extension']} |"
                  for st, v in o['structures'].items()]
            for p_ in o['path']:
                L += ['', f"S = {p_['S']}: step 2 replacement candidates {p_['replacement_candidates'] or 'none'}; step 1 holds {p_['step1']['holds']} "
                          f"(significantly better competitors: {p_['step1']['significantly_worse_than'] or 'none'}; undefined comparisons: {len(p_['step1']['undefined'])})"]
                if p_['step1']['others']:
                    L += ['', '| other | P, metric | X(S) - X(other) | significantly worse |', '|---|---|---|---|']
                    L += [f"| {O} | {k} | {_ti(t)} | {t['significantly_worse']} |" for O, d in p_['step1']['others'].items() for k, t in d.items()]
                if p_['step2']:
                    L += ['', '| C | ' + ' | '.join(f'P{Ps} {X}' for Ps in Pel for X in cfg['selection_rule']['metrics']) + ' | favourable everywhere | n P excl. 0 | candidate | in tied set |',
                          '|---|' + '---|' * (len(Pel) * len(cfg['selection_rule']['metrics']) + 4)]
                    L += [f"| {C} | " + ' | '.join(_ti(v['diffs'][f'P{Ps}|{X}']) for Ps in Pel for X in cfg['selection_rule']['metrics']) + f" | {v['favourable_everywhere']} | {v['n_P_interval_excludes_0']} | {v['replacement_candidate']} | {v['in_tied_set']} |"
                          for C, v in p_['step2'].items()]
            L += [''] + st_line()
    PF = res.get('primary_family')
    if PF:
        L += [f"## Primary family (steady-state seeds; Holm over {PF['family_size']} planned tests, missing counted as not rejected: {PF['missing'] or 'none'}; everything else is uncorrected and descriptive)", '',
              '| test | seed mean | 95% t interval | df | n seeds | p | p (Holm) | rejected | all units (finite window included) |', '|---|---|---|---|---|---|---|---|---|']
        L += [f"| {k} | {_n(v['point'])} | {'-' if not v['ci95'] else '[%.4f, %.4f]' % tuple(v['ci95'])} | {v['df']} | {v['n_seeds']} | {_n(v['p'])} | {_n(v['p_holm'])} | {v['rejected']} | "
              f"{_n(v['all_units']['point'])} ({v['all_units']['class']}) |" for k, v in PF['tests'].items()] + ['']
    if res.get('failed_keys') and res['failed_keys'].get('keys'):
        L += [f"FAILED KEYS (dropped; a job exhausted its retries): {res['failed_keys']['keys']}", '']
    if res.get('confirmation_candidates'):
        L += [f"confirmation stage candidates (contracts 1 and 2): {res['confirmation_candidates']}", '']
    if res.get('stage'):
        L += [f"stage: {res['stage']}", '']
    CR = res.get('criterion_ranking')
    if CR:
        for var, o in CR.items():
            for crit, subs in o['by'].items():
                L += [f"## Criterion vs driven ranking: criterion '{crit}', AR4-RF5 cell {o['cell']}", '',
                      '| subset | criterion argmin | P | metric | Spearman rho (n) | driven argmin | coincides | per-seed rho |', '|---|---|---|---|---|---|---|---|']
                for sn, q in subs.items():
                    for dest in ('P', 'P_all_units'):
                        for Ps, d in q[dest].items():
                            for X, v in d.items():
                                L.append(f"| {sn}{'' if dest == 'P' else ' (all units, finite window incl.)'} | {q['criterion_argmin']} | {Ps} | {X} | {_n(v['spearman']['rho'])} ({v['spearman']['n']}) | {v['driven_argmin']} | {v['argmin_coincides']} | {', '.join(_n(x) for x in v['per_seed_rho'].values())} |")
                L += [''] + st_line()
    for Ps, o in res['P'].items():
        L += [f'## P = {Ps} (L = {cfg["L"]})', '', f"reference: window-mean m2 {_c(o['truth']['m2w'], 4)}, loop area {_c(o['truth']['A'], 5)}, "
              f"periodic stationarity {o['truth']['stationarity']['passed']}", '',
              f'| unit | r (signed) | abs r | {EM} | window-mean m2 ratio | model stationarity | class | {EM} / floor |', '|---|---|---|---|---|---|---|---|']
        for n, u in o['units'].items():
            fm = u['floor_multiples'].get(EM)
            L.append(f"| {n} | {_c(u['r'])} | {_c(u['abs_r'])} | {_c(u[EM])} | {_c(u['m2_ratio'])} | {u['stationarity']['passed']} | {u['class']} | {'-' if fm is None else f'{fm:.1f}'} |")
        ks = list(dict.fromkeys(u['key'] for u in o['units'].values())); sd = sorted({u['seed'] for u in o['units'].values()})
        L += ['', 'signed loop-area error r (point estimates; rows = keys, columns = model seeds):', '', '| key | ' + ' | '.join(f's{s}' for s in sd) + ' | seed mean | seed SD |', '|---|' + '---|' * (len(sd) + 2)]
        for k in ks:
            v = {u['seed']: u['r']['point'] for u in o['units'].values() if u['key'] == k}; a = np.array([x for x in v.values() if x is not None], float)
            L.append(f'| {k} | ' + ' | '.join(_n(v.get(s), 3) for s in sd) + f" | {_n(a.mean() if len(a) else None, 3)} | {_n(a.std(ddof=1) if len(a) > 1 else None, 3)} |")
        L += ['', '| contrast | metric | seeds | STEADY STATE: seed mean, bootstrap 95% | seed-level t 95% (df) | n seeds | all units: seed mean, bootstrap 95% | class | signs agree |', '|---|---|---|---|---|---|---|---|---|']
        for cn, c in o['contrasts'].items():
            for X in cfg['contrasts']['metrics']:
                m = c[X]['all_units']; s = c[X]['steady_state']
                if not m:
                    L.append(f"| {cn} | {X} | {c['seeds']} | - | - | 0 | - | - | - |"); continue
                t = (s or {}).get('seed_t')
                L.append(f"| {cn}{' (primary)' if c['family'] == 'primary' else ''} | {X} | {c['seeds']} | {'-' if not s else _c(s['boot'])} | {_c(t) + (' (df ' + str(t['df']) + ')' if t else '')} | "
                         f"{c[X]['n_eligible_seeds']} | {_c(m['boot'])} | {m['class']} | {m['sign_consistent']} |")
        for bn, bb in o.get('baselines', {}).items():
            L += ['', f"baselines {bn} (sizes {bb['sizes']}, L^-2 from L = {bb['sa_L']}; paired with {bb['compare']})", '',
                  f'| baseline | r | {EM} | d{EM} (base - model) per model | d abs r per model |', '|---|---|---|---|---|']
            for n in dxi.BASE:
                x = bb[n]; pe = '; '.join(f"{m}: {_c(v['d' + EM])}" for m, v in x['paired'].items()); pr = '; '.join(f"{m}: {_c(v['d_abs_r'])}" for m, v in x['paired'].items())
                L.append(f"| {n} | {_c(x['r'])} | {_c(x[EM])} | {pe} | {pr} |")
        L.append('')
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------------------------------------ multiplicity, confirmation stage (r2, r2c)

def holm(p):
    """Holm step-down over EVERY planned test of {name: p}. A missing p (None: the test is undefined, e.g. no steady-state
    seeds) is counted in the family size as p = 1, i.e. never rejected (MINOR 7, r2c). Returns dict(p_holm, rejected
    at 0.05 is decided by the caller, missing=[names])."""
    q = {k: (1. if v is None else float(v)) for k, v in p.items()}; it = sorted((v, k) for k, v in q.items()); m = len(it); adj = {}; run = 0.
    for i, (v, k) in enumerate(it):
        run = max(run, min(1., (m - i) * v)); adj[k] = run
    return dict(p_holm=adj, missing=sorted(k for k, v in p.items() if v is None), family_size=m)


def primary_family(cfg, res):
    """The ONE multiplicity-corrected family of this stage: cfg primary_family.contrasts x metrics x periods, two-sided
    seed-level t tests on the STEADY-STATE aggregate (both-sides-eligible seeds; MINOR 8), Holm over the whole planned
    family with missing tests counted as not rejected (MINOR 7). Every other contrast, the ranking and the rule are
    reported uncorrected. The all-units (finite-window-including) value of each test is listed beside it, flagged."""
    pf = cfg['primary_family']; p = {}; rows = {}
    for Ps, rp in res['P'].items():
        for cn in pf['contrasts']:
            for X in pf['metrics']:
                c = (rp['contrasts'].get(cn) or {}).get(X) or {}; ss = (c.get('steady_state') or {}).get('seed_t') or {}; au = (c.get('all_units') or {}).get('seed_t') or {}
                k = f'{cn}|P{Ps}|{X}'; p[k] = ss.get('p')
                rows[k] = dict(point=ss.get('point'), ci95=ss.get('ci95'), df=ss.get('df'), p=ss.get('p'), n_seeds=(c.get('steady_state') or {}).get('n_seeds'),
                               all_units=dict(point=au.get('point'), ci95=au.get('ci95'), df=au.get('df'), **{'class': (c.get('all_units') or {}).get('class')}))
    h = holm(p); a = pf.get('alpha', 0.05)
    for k in rows:
        rows[k].update(p_holm=h['p_holm'][k], rejected=bool(p[k] is not None and h['p_holm'][k] < a), missing=p[k] is None)
    return dict(family_size=h['family_size'], missing=h['missing'], alpha=a, tests=rows,
                note='Holm over the whole planned family on steady-state seeds; missing tests count as not rejected; all other comparisons are uncorrected and descriptive')


def confirm_candidates(cfg, res):
    """Structures of the confirmation stage (contracts 1 and 2), fixed by contract-0 results: the rule's choice F0, the
    tied set, every replacement candidate the rule's final step listed, and the current main model AR4-RF5 (when not a
    failed key); if that leaves fewer than two, the structure with the next-lowest criterion mean is added. Order: cfg
    structures. Returns (candidates, F0)."""
    o = res['selection_rule']['by']['selection']; F0 = o['decision']['F0']; avail = list(o['structures'])
    cand = set(o['tied_set']) | set(o['replacement_candidates']) | set(o['decision'].get('replacement_candidates', [])) | {F0} | ({'AR4-RF5'} & set(avail))
    if len(cand) < 2:
        rest = sorted((v['mean'], st) for st, v in o['structures'].items() if st not in cand)
        if rest:
            cand.add(rest[0][1])
    return [s for s in cfg['structures'] if s in cand], F0


def confirm_cfg(cfg, res, k, score_sha):
    """cfg of the confirmation run on contract k: the candidates re-trained from scratch on contract k with the same recipe
    (no reused nets), every candidate with the same seeds (seed-paired), the same protocols, extension rule, hires
    criterion, floor and L <= 24 baselines; its own output directory, RNG root, lock and (fresh) reference. The reference
    model of its contrasts is F0, the contract-0 rule's choice (M2)."""
    cc = cfg['confirmation']; con = cc['contracts'][str(k)]; cand, F0 = confirm_candidates(cfg, res); c = json.loads(json.dumps(cfg))
    for x in ('confirmation', 'matched_control', 'primary_family', 'seeds_note'):
        c.pop(x, None)
    c.update(name=f"N13 drive_structure confirmation stage, contract {k} ({cfg['plan']})", rng_root=f"{cfg['rng_root']}_c{k}", contract=con['dir'], contract_id=con['contract_id'],
             existing={}, arms={}, seeds=list(cc['seeds']), seeds_by_key={}, structures={s: cfg['structures'][s] for s in cand},
             stage=dict(kind='confirmation', contract=int(k), candidates=cand, F0=F0, branch=res['selection_rule']['by']['selection']['decision']['branch'],
                        from_score_sha256=score_sha, stage1_lock_sha256=res['binding']['lock_sha256']))
    c['baselines'] = {b: dict(v, compare=cand) for b, v in cfg.get('baselines', {}).items() if b == 'Lle24'}
    c['contrasts'] = dict(metrics=cfg['contrasts']['metrics'],
                          confirm={f'{s}_minus_{F0}': dict(terms={s: 1, F0: -1}, text=f'{s} minus {F0} (contract-0 choice), contract {k}') for s in cand if s != F0},
                          pairs={f'{a}_minus_{b}': dict(terms={a: 1, b: -1}, text=f'{a} minus {b}, contract {k}') for i, a in enumerate(cand) for b in cand[i + 1:] if F0 not in (a, b)})
    c['criterion_ranking'] = dict(subsets={'all': cand}, ar4rf5_cell='AR4-RF5', ar4rf5_alongside='AR4-RF5', metrics=cfg['contrasts']['metrics'])
    c['selection_rule'] = dict(cfg['selection_rule'], structures=cand, ar4rf5_cell='AR4-RF5')
    return c


def stage_confirmcfg(cfg, out, k, dest):
    """Writes the confirmation cfg of contract k from the finished contract-0 run (OUT/DONE, OUT/score.json). The file is a
    deterministic function of cfg.json and score.json, published by exclusive link of a complete temporary file
    (MINOR 10: a reader on the other host never sees a partial file); an existing file must be identical."""
    if not (out / 'DONE').exists():
        raise RuntimeError('the confirmation stage needs the finished contract-0 run (OUT/DONE)')
    res = json.loads((out / 'score.json').read_text()); c = confirm_cfg(cfg, res, k, lock.sha256(out / 'score.json')); recipe_check(c); txt = json.dumps(c, indent=1, ensure_ascii=False)
    if contract_id(resolve(c['contract'])) != c['contract_id']:
        raise RuntimeError(f"contract {k}: id differs from cfg confirmation.contracts")
    if not dest.exists():
        tmp = dest.with_name(f'.{dest.name}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}'); tmp.write_text(txt)
        try:
            os.link(tmp, dest)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    if dest.read_text() != txt:
        raise RuntimeError(f'{dest} exists and differs from the cfg derived now; refusing')
    print('confirmation cfg', dest, 'candidates', c['stage']['candidates'], 'F0', c['stage']['F0'], flush=True); return c


def pooled_t(groups, extra_var=None):
    """Mean of the group means of paired differences with a pooled within-group variance: estimate = mean_k(mean_k),
    s_p^2 = sum_k (n_k - 1) s_k^2 / df, df = sum_k (n_k - 1), SE = sqrt(s_p^2 sum_k (1 / n_k) + sum_k v_k) / K. Groups
    (contracts) are fixed blocks; the seed is the replication unit. v_k (MINOR 6, r2c): the sampling variance of group k's
    mean that the seed spread cannot contain - the reference of a contract is shared by all its seeds - taken as the
    squared bootstrap SD of the seed-mean contrast (truth replicates and model chains resampled; conservative, since the
    model-chain part is already in s_k). Returns dict(mean, se, df, ci95, p, n_groups, extra_var)."""
    from scipy import stats
    ev = list(extra_var) if extra_var is not None else [0.] * len(groups); g, v = [], []
    for x, e in zip(groups, ev):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if len(x) > 1:
            g.append(x); v.append(0. if e is None or not np.isfinite(e) else float(e))
    K = len(g)
    if not K:
        return dict(mean=None, se=None, df=0, ci95=None, p=None, n_groups=0, extra_var=[])
    df = sum(len(x) - 1 for x in g); sp2 = sum((len(x) - 1) * x.var(ddof=1) for x in g) / df; m = float(np.mean([x.mean() for x in g]))
    se = math.sqrt(sp2 * sum(1 / len(x) for x in g) + sum(v)) / K
    t = _t975(df); p = float(2 * stats.t.sf(abs(m / se), df)) if se > 0 else (0. if m != 0 else 1.)
    return dict(mean=m, se=float(se), df=int(df), ci95=[m - t * se, m + t * se], p=p, n_groups=K, extra_var=v)


def stage_confirm_summary(cfg, out, outs):
    """Cross-contract summary and the CLOSED confirmation decision (M2, r2c). outs: {contract k: confirmation output dir}; it
    must contain EVERY contract of cfg confirmation.contracts (MINOR 5). Reference model F0 = the contract-0 rule's choice
    (recorded in each confirmation cfg). For every candidate C != F0 and metric X:
      per contract (0 descriptive - it chose the candidates; 1, 2 confirmatory): steady-state composite of the seed-paired
        difference d = X(C) - X(F0): the mean over the contract's eligible periods (reference stationary) of the per-seed
        values, over the seeds whose two units are eligible at all those periods; the all-units composite beside it,
        flagged; per-period seed-level t intervals.
      confirmatory: pooled_t over contracts 1 and 2 with the reference sampling variance added (MINOR 6); n_groups shown.
    Primary family: E_m2_phase (cfg confirmation.primary_metric) for every C, Holm over the candidates, missing = not
    rejected. AR4-RF5 - F0 is part of it whenever AR4-RF5 is a candidate other than F0 (and flagged).
    DECISION: if some C has p_holm < alpha with a negative confirmatory difference, the final structure is the one of them
    with the smallest confirmatory difference (ties: the simpler), branch 'confirmation_replaces'; otherwise the final
    structure is F0, branch 'F0_confirmed'. Flags: candidates whose confirmatory sign is opposite to their contract-0 sign
    (sign_reversal; also when not significant), and whether the composite was steady-state in every contract."""
    cc = cfg['confirmation']; need = sorted(int(x) for x in cc['contracts'])
    if sorted(int(k) for k in outs) != need:
        raise RuntimeError(f'confirm_summary needs the confirmation runs of contracts {need}, got {sorted(outs)}')
    R = {0: json.loads((out / 'score.json').read_text())}; cand, F0 = confirm_candidates(cfg, R[0])
    for k, o in outs.items():
        r = json.loads((Path(o) / 'score.json').read_text()); st = json.loads((Path(o) / 'cfg_effective.json').read_text()).get('stage') or {}
        if st.get('candidates') != cand or st.get('F0') != F0 or st.get('from_score_sha256') != lock.sha256(out / 'score.json') or not (Path(o) / 'DONE').exists():
            raise RuntimeError(f'contract {k}: not a finished confirmation run of this contract-0 result')
        R[int(k)] = r
    key = lambda k, s: (cc['cell0'] if s == 'AR4-RF5' else s) if k == 0 else s; seeds = lambda k, s: R[k]['seeds'][key(k, s)]
    res = dict(candidates=cand, F0=F0, branch0=R[0]['selection_rule']['by']['selection']['decision']['branch'], contracts=sorted(R), tests={})

    def comp(k, C, X, el):
        cs = sorted(set(seeds(k, C)) & set(seeds(k, F0))); Ps = eligible_periods(R[k]) if el else list(R[k]['P'])
        if not Ps:
            return np.array([]), Ps
        d = [np.array(_unit_vals(R[k], P, key(k, C), X, cs, el), float) - np.array(_unit_vals(R[k], P, key(k, F0), X, cs, el), float) for P in Ps]
        return np.mean(d, 0), Ps

    def boot_var(k, C, X, Ps):
        if k == 0 or not Ps:
            return 0.
        sd = [(((R[k]['P'][P]['contrasts'].get(f'{C}_minus_{F0}') or {}).get(X) or {}).get('steady_state') or {}).get('boot', {}).get('sd') for P in Ps]
        return float(sum(x ** 2 for x in sd if x is not None) / len(Ps) ** 2)
    pv = {}
    for C in [s for s in cand if s != F0]:
        res['tests'][C] = {}
        for X in cfg['contrasts']['metrics']:
            per = {}
            for k in sorted(R):
                d, Ps = comp(k, C, X, True); da, _ = comp(k, C, X, False)
                per[str(k)] = dict(composite=t_interval(d), eligible_periods=Ps, n_seeds=int(np.isfinite(d).sum()) if len(d) else 0, boot_var=boot_var(k, C, X, Ps),
                                   composite_all_units=dict(t_interval(da), **{'class': 'includes_finite_window'}),
                                   **{f'P{P}': t_interval(np.array(_unit_vals(R[k], P, key(k, C), X, sorted(set(seeds(k, C)) & set(seeds(k, F0))), True)) -
                                                          np.array(_unit_vals(R[k], P, key(k, F0), X, sorted(set(seeds(k, C)) & set(seeds(k, F0))), True))) for P in R[k]['P']})
            confk = [k for k in sorted(R) if k != 0]
            conf = pooled_t([comp(k, C, X, True)[0] for k in confk], [per[str(k)]['boot_var'] for k in confk])
            m0 = per['0']['composite']['mean']; s_rev = bool(m0 is not None and conf['mean'] is not None and np.sign(m0) != np.sign(conf['mean']))
            res['tests'][C][X] = dict(per_contract=per, confirmatory=conf, descriptive_all_contracts=pooled_t([comp(k, C, X, True)[0] for k in sorted(R)]),
                                      sign_reversal_vs_contract0=s_rev, steady_state_in_every_contract=all(per[str(k)]['eligible_periods'] for k in sorted(R)),
                                      is_current_main=C == 'AR4-RF5')
            if X == cc['primary_metric']:
                pv[C] = conf['p']
    h = holm(pv); a = cc.get('alpha', 0.05)
    better = [C for C in pv if pv[C] is not None and h['p_holm'][C] < a and res['tests'][C][cc['primary_metric']]['confirmatory']['mean'] < 0]
    final = min(better, key=lambda C: (res['tests'][C][cc['primary_metric']]['confirmatory']['mean'], complexity(cfg, C), C)) if better else F0
    res['primary'] = dict(metric=cc['primary_metric'], statistic='steady-state composite over the eligible periods, contracts 1-2 pooled (pooled_t with reference variance)',
                          family_size=h['family_size'], missing=h['missing'], alpha=a, p=pv, p_holm=h['p_holm'],
                          note='Holm over the candidates (missing = not rejected); every other entry is descriptive and uncorrected')
    res['decision'] = dict(final=final, branch='confirmation_replaces' if better else 'F0_confirmed', F0=F0, significantly_better_than_F0=better,
                           sign_reversals=[C for C in res['tests'] if res['tests'][C][cc['primary_metric']]['sign_reversal_vs_contract0']])
    L = ['# N13 confirmation summary (contracts 1 and 2 confirm; contract 0 chose the candidates)', '',
         f"candidates {cand}; reference model F0 = {F0} (contract-0 branch {res['branch0']}); contracts {res['contracts']}", '',
         f"DECISION: final structure {final} ({res['decision']['branch']}); significantly better than F0: {better or 'none'}; sign reversals vs contract 0: {res['decision']['sign_reversals'] or 'none'}", '',
         f"primary family: {cc['primary_metric']} steady-state composite, C minus {F0}, contracts 1-2 pooled, Holm over {h['family_size']} tests (missing: {h['missing'] or 'none'})", '',
         '| C | metric | confirmatory difference (contracts 1-2) | n_groups | p | p (Holm) | per contract composite (steady state) | sign reversal | all contracts (descriptive) |', '|---|---|---|---|---|---|---|---|---|']
    for C, tx in res['tests'].items():
        for X, v in tx.items():
            pr = X == cc['primary_metric']; cf = v['confirmatory']
            L.append(f"| {C}{' (current main)' if v['is_current_main'] else ''} | {X}{' (primary)' if pr else ''} | {_ti(cf)} | {cf['n_groups']} | {_n(cf['p'])} | {_n(h['p_holm'][C]) if pr else '-'} | "
                     + '; '.join(f"c{k}: {_ti(p['composite'])} [P {','.join(p['eligible_periods']) or '-'}]" for k, p in v['per_contract'].items()) + f" | {v['sign_reversal_vs_contract0']} | {_ti(v['descriptive_all_contracts'])} |")
    (out / 'confirm_summary.json').write_text(json.dumps(res, indent=1)); (out / 'confirm_summary.md').write_text('\n'.join(L) + '\n'); print('confirm summary ok', flush=True)
    return res


# ------------------------------------------------------------------------------------------------ driver / status

GROUPS = ('train', 'hires', 'emu', 'small', 'truth')


def status(cfg, out, stage, extra=None):
    J = jobs(cfg, out); st = {}
    for s in GROUPS:
        js = [j for j in J if j['stage'] == s]
        st[s] = dict(done=sum(is_done(out, j) for j in js), total=len(js), failed=[j['id'] for j in js if exhausted(out, j, cfg)])
    run = []
    for d in sorted((out / 'jobs').glob('[!.]*')) if (out / 'jobs').exists() else []:
        o = _read_json(d / 'owner.json') or {}; T = o.get('token')
        if T and not (d / f'released.{T}').exists():
            hb = _read_json(d / f'hb.{T}') or {}; run.append(dict(job=d.name, host=o.get('host'), gpu=o.get('gpu'), block=hb.get('block'), N=hb.get('N'),
                                                               hb_age_s=round(time.time() - hb['t']) if 't' in hb else None))
    cf = sorted(p.name for p in (out / 'conflict').glob('*.json')) if (out / 'conflict').exists() else []
    s = dict(stage=stage, jobs=st, jobs_done=sum(v['done'] for v in st.values()), jobs_total=len(J), running=run, conflicts=dict(n=len(cf), fatal=[c for c in cf if '.FATAL.' in c]),
             extension={k: (ext_decision(out, k) or {}).get('triggered') for k in keys(cfg) if cfg.get('extension') and k not in cfg['existing']},
             host=HOST, pid=os.getpid(), updated_utc=time.strftime('%F %T', time.gmtime()), updated_epoch=time.time(), **(extra or {}))
    _put_json(out / 'STATUS.json', s); return st


def driver(cfg, out, cfg_path, cfg_src, poll=60):
    if (out / 'DONE').exists():
        print('DONE already present'); return 0
    if (out / 'FAILED').exists():
        os.replace(out / 'FAILED', out / f'FAILED.prev.{int(time.time())}')
    t0 = time.time(); ver = set()
    try:
        def wait(stage, groups):
            while True:
                ext_ok = (out / 'LOCK.json').exists() or decide_ext(cfg, out)   # S5 trigger decisions: before the lock only
                st = status(cfg, out, stage, dict(started_epoch=t0))
                for j in jobs(cfg, out):
                    if j['id'] not in ver and is_done(out, j):
                        if lock.sha256(out / j['file']) != done_rec(out, j)['sha256']:
                            conflict(out, j, 'FATAL', reason='driver: file sha differs from its done record')
                        ver.add(j['id'])
                if fatal(out):
                    raise RuntimeError(f'FATAL conflicts: {[p.name for p in fatal(out)]}')
                bad = [x for g in groups for x in st[g]['failed']]
                if bad:
                    raise RuntimeError(f'jobs failed on more than {cfg["jobs"]["retries"]} distinct cards: {bad}')
                if ext_ok and all(st[g]['done'] == st[g]['total'] for g in groups):
                    return
                if (out / 'STOP').exists():
                    raise RuntimeError('STOP file present')
                time.sleep(poll)
        wait('train+hires+emu+small', ('train', 'hires', 'emu', 'small'))
        if not (out / 'LOCK.json').exists():
            if cfg.get('criterion_floor'):
                status(cfg, out, 'criterion_floor'); stage_floor(cfg, out)
            if not all((out / f).exists() for f in base_files(cfg)):
                status(cfg, out, 'baseline'); stage_baseline(cfg, out)
            status(cfg, out, 'lock'); stage_lock(cfg, out, cfg_path, cfg_src)
        truth_go(out); wait('truth', ('truth',))
        if not (out / 'truth' / 'TRUTH_MANIFEST.json').exists():
            _, d = truth_tag(out); lock.write_truth_manifest(out, [j['file'] for j in jobs(cfg, out) if j['stage'] == 'truth'], d)
        status(cfg, out, 'score'); stage_score(cfg, out)
        (out / 'DONE').write_text(time.strftime('%F %T') + '\n'); status(cfg, out, 'done', dict(started_epoch=t0))
        for f in (out / 'ckpt').glob('*'):
            f.unlink()
        return 0
    except Exception:
        tb = traceback.format_exc(); (out / 'FAILED').write_text(tb); print(tb, flush=True)
        try:
            status(cfg, out, 'failed', dict(reason=tb.strip().splitlines()[-1]))
        except Exception:
            pass
        return 1


def statuscheck(cfg, out):
    """0 DONE or fresh STATUS; 2 FAILED; 3 FATAL conflict; 1 stale/unreadable STATUS."""
    if (out / 'DONE').exists():
        print('DONE'); return 0
    s = _read_json(out / 'STATUS.json')
    if (out / 'FAILED').exists() or (s or {}).get('stage') == 'failed':
        print('FAILED'); return 2
    if fatal(out):
        print('FATAL conflict:', [p.name for p in fatal(out)]); return 3
    if not s:
        print('no readable STATUS.json'); return 1
    age = time.time() - s['updated_epoch']; ok = age <= cfg['jobs']['status_stale_s']
    print(f"STATUS {'ok' if ok else 'STALE'}: stage {s['stage']}, updated {age:.0f} s ago, {s['jobs_done']}/{s['jobs_total']} jobs, "
          f"{json.dumps(s['jobs'])}, running {len(s['running'])}, conflicts {s['conflicts']['n']}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ benchmark

def stage_bench(cfg, out, iters=40, nblk=40, nrec=20, warm=5):
    """Dedicated-card timing per structure: training iterations (real contract data, train chains, lr 2e-3), one rollout
    validation pass scaled from a short eq_curve, and driven rollout s/block and s/record at L x chains; truth s/block.
    Writes OUT_bench/bench.json with per-job hours and the GPU-hour total. Timing only: nothing is saved but the json."""
    from h2hlib.kernels import chain_split, validation_nll
    from h2hlib.rollout import eq_curve
    t = cfg['train']; sel = t['selection']; C = contract_of(cfg); L = cfg['L']; B = cfg['chains']; DS = {}

    def split_for(key):
        z = (tuple(train_sizes_of(cfg, key)), train_on_quench_of(cfg, key))
        if z not in DS:
            DS[z] = chain_split(C.training_data(list(z[0]), quench=z[1]), sel['val_frac'], sel.get('split_seed', 20261020))
        return DS[z][:2]
    res = dict(host=HOST, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', utc=time.strftime('%F %T', time.gmtime()), structs={})
    sync = (lambda: torch.cuda.synchronize()) if DEV == 'cuda' else (lambda: None)
    for st in keys(cfg):
        s = spec(cfg, st); tr, va = split_for(st); torch.manual_seed(1); k = factory_of(s, arch_of(cfg, st))(); r = {}
        sync(); a = time.time(); train_kernel(k, tr, warm, 1, lr=2e-3, quench_fraction=t['quench_fraction']); sync()
        a = time.time(); train_kernel(k, tr, iters, 1, lr=2e-3, quench_fraction=t['quench_fraction']); sync(); r['s_per_iter'] = (time.time() - a) / iters
        a = time.time(); validation_nll(k, va); sync(); r['s_per_val_nll'] = time.time() - a
        rc = sel['rollout']; nsteps = 60; tot = 0.
        for fr, T, kind in va:
            if kind != 'eq':
                continue
            grid = np.unique(np.round(np.asarray(T, float), 7)); sync(); a = time.time()
            eq_curve('emu', k, 2 * fr.shape[-1], grid, rc['chains'], nsteps // 2, nsteps // 2, 'bench', label='bench'); sync()
            tot += (time.time() - a) / nsteps * (rc['burn'] + rc['nrec'])
        r['s_per_rollout_val'] = tot
        p = proto_of(cfg, cfg['periods'][0]['P']); meter = SkMeter(L, B, cfg['fft_chunk']); g = gen('bench', st, L)
        ys = kernel_init_eq(B, L // 2, g)[:, None].repeat(1, s['hist'], 1, 1); Tt = torch.full((B,), 2.27, device=DEV)
        if DEV == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for i in range(warm + nblk):
            if i == warm:
                sync(); a = time.time()
            yn = k.step(ys, Tt, g); ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
        sync(); r['s_per_block'] = (time.time() - a) / nblk; a = time.time()
        for i in range(nrec):
            meter(yn); yn.mean((1, 2)); coarse_energy(yn)
        sync(); r['s_per_record'] = (time.time() - a) / nrec
        r['peak_mem_GB'] = torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else None; r['n_params'] = sum(x.numel() for x in k.emu.parameters())
        res['structs'][st] = r; print(st, {a: round(b, 5) if isinstance(b, float) else b for a, b in r.items()}, flush=True); del k, ys
    from h2hlib.sim import Micro, coarse
    g = gen('bench', 'truth', L); sm = Micro(L, np.full(B, 2.27), g); x = sm.init(B); sync(); a = time.time()
    for _ in range(nblk):
        for _ in range(TAU):
            x = sm.step(x)
    sync(); res['truth'] = dict(s_per_block=(time.time() - a) / nblk); a = time.time()
    for _ in range(nrec):
        meter(coarse(x))
    sync(); res['truth']['s_per_record'] = (time.time() - a) / nrec
    res['jobs'] = estimate(cfg, res); res['total_gpu_h'] = sum(v['hours'] for v in res['jobs'].values())
    res['by_stage_gpu_h'] = {s: sum(v['hours'] for v in res['jobs'].values() if v['stage'] == s) for s in GROUPS}
    res['by_key_gpu_h'] = {k: sum(v['hours'] for n, v in res['jobs'].items() if v.get('key') == k) for k in keys(cfg)}
    res['extension_upper_bound'] = estimate_ext(cfg, res)
    (out).mkdir(parents=True, exist_ok=True); (out / 'bench.json').write_text(json.dumps(res, indent=1))
    print('total GPU-h', round(res['total_gpu_h'], 1), {k: round(v, 1) for k, v in res['by_stage_gpu_h'].items()}, flush=True)
    return res


def _rates(cfg, b, key):
    """Benchmark rates of a key (its own entry, else its structure's: identical network, e.g. further seeds)."""
    return b['structs'].get(key) or b['structs'][struct_key(cfg, key)]


def estimate(cfg, b):
    """Per-job hours of the static design (no extension arms). train: base grid iterations (+ one expansion candidate of
    2 x max iters, as in emu_s1; 'hours_two_expansions' adds a second one) x s_per_iter, validation NLL every eval_every
    and at the end, one rollout validation per candidate. hires: (hires chains / selection rollout chains) x the
    structure's L <= 24 rollout-validation time. emu/truth/small: blocks x s_per_block + records x s_per_record."""
    sel = cfg['train']['selection']; out = {}
    base = [it for _ in sel['lr'] for it in sel['iters']]; exp = [2 * max(sel['iters'])]
    for j in jobs(cfg):
        key = split_model(j['role'])[0] if j['stage'] in ('train', 'hires', 'emu') else None
        if j['stage'] == 'train':
            r = _rates(cfg, b, key); its = base + exp
            sec = sum(i * r['s_per_iter'] + (i // sel['eval_every'] + 1) * r['s_per_val_nll'] + r['s_per_rollout_val'] for i in its)
            out[j['id']] = dict(stage='train', key=key, hours=sec / 3600, hours_two_expansions=(sec + max(sel['iters']) * r['s_per_iter'] + r['s_per_rollout_val']) / 3600)
        elif j['stage'] == 'hires':
            out[j['id']] = dict(stage='hires', key=key, hours=cfg['hires']['chains'] / sel['rollout']['chains'] * b['structs'][struct_key(cfg, key)]['s_per_rollout_val'] / 3600)
        else:
            if j['stage'] == 'emu':
                r = _rates(cfg, b, key); sb = r['s_per_block']
            else:   # truth at L; small sizes: L^2 scaling of the truth rate, floored at 5% (launch overhead dominates tiny lattices)
                r = b['truth']; sb = r['s_per_block'] * max((j['L'] / cfg['L']) ** 2, .05)
            out[j['id']] = dict(stage=j['stage'], key=key, blocks=j['blocks'], nrec=j['nrec'], hours=(j['blocks'] * sb + j['nrec'] * r['s_per_record']) / 3600)
    return out


def estimate_ext(cfg, b):
    """Upper bound of the GPU-hours an extension arm adds per key if it is triggered and every seed's checkpoint changes:
    one candidate of 2 x (2 x max grid iters) iterations (the base model ended on the expanded budget), its validation
    evaluations and rollout validation, plus the driven rollouts and the high-resolution criterion of every seed."""
    sel = cfg['train']['selection']; it = 4 * max(sel['iters']); J = estimate(cfg, b); o = {}
    for key in [k for k in keys(cfg) if k not in cfg['existing']]:
        r = _rates(cfg, b, key); n = len(seeds_of(cfg, key))
        tr = (it * r['s_per_iter'] + (it // sel['eval_every'] + 1) * r['s_per_val_nll'] + r['s_per_rollout_val']) / 3600
        ev = sum(v['hours'] for v in J.values() if v['stage'] in ('emu', 'hires') and v.get('key') == key) / n
        o[key] = dict(n_seeds=n, train_h_per_seed=tr, eval_h_per_seed=ev, upper_bound_gpu_h=n * (tr + ev))
    return o


def freeze_list(cfg_path):
    """Every file the freeze manifest must list (S1): the study's own files and everything dstr.lock_code locks (the frozen
    code this study imports, the contract manifest, the I5 recipe, nets, manifests and selection records, the benchmark),
    as paths relative to the P3 root."""
    cfg = json.loads(Path(cfg_path).read_text()); own = [HERE / f for f in ('PLAN.md', 'cfg.json', 'run_dstr.sh', 'dstr.py', 'tests_dstr.py', 'tests_twohost.py')]   # every test file of the study (MINOR 11)
    own += [resolve(c['dir']) / 'contract.json' for c in (cfg.get('confirmation') or {}).get('contracts', {}).values()]   # r2: the confirmation contracts
    return sorted({os.path.relpath(Path(p).resolve(), P3) for p in lock_code(cfg, HERE / 'cfg.json') + [str(x) for x in own]})


def freeze_check(manifest, cfg_path):
    """Launcher gate (S1): the manifest must list every file of freeze_list and every listed file must have the recorded
    sha256 (code / config pinning is advisory in the released code: a warning); the cfg must be a production cfg (no smoke
    flag) with the busy-card guard on (RuntimeError otherwise)."""
    m = json.loads(Path(manifest).read_text())['files']; need = set(freeze_list(cfg_path)); miss = sorted(f for f in need - set(m) if (P3 / f).is_file())
    if miss:
        warnings.warn(f'freeze manifest does not list {len(miss)} locked files, e.g. {miss[:5]}')
    bad = [f for f, h in m.items() if not (P3 / f).is_file() or lock.sha256(P3 / f) != h]
    if bad:
        warnings.warn(f'files differ from the freeze manifest: {bad[:8]}')
    cfg = json.loads(Path(cfg_path).read_text())
    if 'smoke' in cfg or cfg['jobs'].get('exclusive_card') is not True:
        raise RuntimeError('cfg is a smoke cfg or jobs.exclusive_card is not true')
    return len(m)


# ------------------------------------------------------------------------------------------------ main

def effective_cfg(cfg_path, out):
    cfg = json.loads(Path(cfg_path).read_text()); out.mkdir(parents=True, exist_ok=True); p = out / 'cfg_effective.json'
    if p.exists():
        if json.loads(p.read_text()) != cfg:
            raise RuntimeError(f'{p} differs from {cfg_path}; refusing (one output directory = one config)')
    else:
        tmp = out / f'.cfg_effective.{HOST}.{os.getpid()}'; tmp.write_text(json.dumps(cfg, indent=1))
        try:
            os.link(tmp, p)
        except FileExistsError:
            pass
        tmp.unlink()
        if json.loads(p.read_text()) != cfg:
            raise RuntimeError(f'{p} differs from {cfg_path}')
    return cfg, p


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--contract', type=int); ap.add_argument('--dest'); ap.add_argument('--outs', nargs='*', default=[])
    a = ap.parse_args(argv); out = Path(a.out).resolve()
    if a.stage == 'confirmcfg':        # r2: cfg of the confirmation run on contract --contract, from the finished contract-0 run in --out
        cfg = json.loads(Path(a.cfg).read_text()); stage_confirmcfg(cfg, out, a.contract, Path(a.dest or HERE / f'cfg_confirm_c{a.contract}.json')); return 0
    if a.stage == 'confirm_summary':   # r2: --outs k=DIR ... (finished confirmation runs)
        cfg = json.loads(Path(a.cfg).read_text()); stage_confirm_summary(cfg, out, {int(x.split('=')[0]): x.split('=', 1)[1] for x in a.outs}); return 0
    if a.stage == 'bench':
        cfg = json.loads(Path(a.cfg).read_text()); recipe_check(cfg); stage_bench(cfg, out); return 0
    if a.stage == 'freezelist':   # the files a FREEZE_MANIFEST.json must list (--out is ignored)
        print('\n'.join(freeze_list(a.cfg))); return 0
    if a.stage == 'freeze':       # writes the manifest to --out (refuses to overwrite); run only after the audit
        files = {f: lock.sha256(P3 / f) for f in freeze_list(a.cfg)}
        with open(out, 'x') as f:
            json.dump(dict(study='N13 drive_structure', created_utc=time.strftime('%F %T', time.gmtime()), files=files), f, indent=1)
        print('wrote', out, len(files), 'files'); return 0
    cfg, cp = effective_cfg(a.cfg, out)
    bp = HERE / 'OUT_bench' / 'bench.json'
    BENCH[0] = json.loads(bp.read_text()) if bp.exists() and out.parent == HERE else None
    if a.stage == 'plan':
        recipe_check(cfg); J = jobs(cfg, out)
        for s in GROUPS:
            js = [j for j in J if j['stage'] == s]
            print(s, len(js), 'jobs', ('est GPU-h %.1f' % (sum(est_cost(j, BENCH[0]) for j in js) / 3600)))
        for j in J:
            print(j['id'], j['stage'], j.get('blocks'), j.get('deps'))
        return 0
    if a.stage == 'worker':
        return worker(cfg, out)
    if a.stage == 'driver':
        return driver(cfg, out, cp, a.cfg)
    if a.stage == 'lock':
        stage_lock(cfg, out, cp, a.cfg); return 0
    if a.stage == 'floor':
        print(json.dumps(stage_floor(cfg, out)['sets'], indent=1)); return 0
    if a.stage == 'score':
        stage_score(cfg, out); return 0
    if a.stage == 'statuscheck':
        return statuscheck(cfg, out)
    if a.stage == 'status':
        print(json.dumps(status(cfg, out, 'manual'), indent=1)); return 0
    raise SystemExit(f'unknown stage {a.stage}')


if __name__ == '__main__':
    sys.exit(main())
