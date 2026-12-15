"""N18 adapter: run the FROZEN studies/driven_xi/dxi.py (runner, scorer, lock) unchanged with the G and D kernels.

Usage (same stages and arguments as dxi.py):  python -B pw_dxi.py <stage> --cfg cfg_dxi_A.json --out OUT_dxi_A
                                                                        (run B: cfg_dxi_B.json, OUT_dxi_B)
What the adapter does to the imported dxi module (no file is edited; N16's lk_dxi is imported for its non-finite check
and its selection-record list, and is NOT installed):
  * dxi.kernel_of: a kernel whose cfg type is 'pw_gao' (Gao type) or 'pw_diff' (Tan type) is loaded from its net +
    manifest (pw.py select): file sha256 == cfg sha256 == manifest net_sha256, manifest contract_id == cfg contract_id ==
    id of the contract directory, J2 == cfg J2, train sizes within the contract, manifest type and family == cfg, hist == 1;
    for pw_diff additionally cfg sampler == manifest sampler (the sampler fixed by the sampler check). Type 'n13' (an N13
    structure as main model, cfg main_model loader n13; not in force) is loaded by N13's own loader (pwlib/n13.py -> dstr.model_kernel, pinned
    hash, contract id, J2, structure). Any other type falls through to dxi's own kernel_of, unchanged.
  * dxi.run_driven: hist > 1 emulators (only with an N13 main model) go to N13's dstr.run_driven_h, the runner N13 used for its H2 drive
    rollouts (history carried across segments; bitwise dxi.run_driven(segmented=False), N13 tests and tests_pw 11);
    the frozen dxi.run_driven refuses segmented hist-2 runs. Everything else (hist 1, truth, small) = dxi.run_driven.
  * dxi.LIBS gets this file, pw.py, pw_post.py, pw_worker.py, pwlib/*.py, PLAN.md, cfg_pw.json and the N16
    modules this code imports (lk.py, lk_cards.py, lk_dxi.py, lk_pair.py, lk_post.py, lk_worker.py, lklib/*.py), so they are hashed
    into LOCK.json with the predictions (dxi.lock_code also locks every net and its manifest).
  * dxi.lock_code additionally locks, for an n13 kernel, its N13 bundle (selection.json, bundle.json), train done
    record and N13 cfg_effective.json, and the selection records (lk_dxi.selection_files: <selection_dir>/SELECTION.json with
    sha256 == cfg selection_sha256, GATE_TABLE.md, every sel/*.json (train, gate and sampler-check records) and every
    ref/*.json) plus the sampler-check arrays and records check/*.npz, check/*.json.
  * dxi.run_job: lk_dxi.run_job (NaN / inf in a recorded m or ec is a failure of the card; GPU fault policy).
  * with env PW_FREEZE_STAGE=dxiA|dxiB (set by run_n18.sh / pw_dxi_worker.sh) the freeze is re-checked before the lock,
    before the truth stage and before scoring.
Role names stay those of dxi (emu_s<k>); cfg 'role_map' says which family each role is; pw_post.py renames them.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pwlib import frozen  # noqa: E402

import lk_dxi  # noqa: E402  (N16 adapter, frozen; import only - never install()ed here)
dxi = lk_dxi.dxi
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402

PW_TYPES = ('pw_gao', 'pw_diff')
LK = frozen.LK
EXTRA_LIBS = sorted([HERE / 'pw_dxi.py', HERE / 'pw.py', HERE / 'pw_post.py', HERE / 'pw_worker.py', HERE / 'PLAN.md', HERE / 'cfg_pw.json']
                    + list((HERE / 'pwlib').glob('*.py'))
                    + [frozen.NEXT / 'drive_structure' / 'dstr.py', frozen.NEXT / 'factorial' / 'fmodel.py', frozen.NEXT / 'driven_addons' / 'eligibility.py']
                    + [LK / 'lk.py', LK / 'lk_cards.py', LK / 'lk_dxi.py', LK / 'lk_pair.py', LK / 'lk_post.py', LK / 'lk_worker.py'] + list((LK / 'lklib').glob('*.py')))
_orig_kernel_of = dxi.kernel_of
_orig_lock_code = dxi.lock_code
_orig_stage_lock = dxi.stage_lock
_orig_stage_score = dxi.stage_score
_orig_truth_go = dxi.truth_go
_orig_run_driven = dxi.run_driven
from pwlib import n13  # noqa: E402


def _freeze(where):
    st = os.environ.get('PW_FREEZE_STAGE')
    if st:
        import pw_freeze_check
        if pw_freeze_check.main(st) != 0:
            raise RuntimeError(f'freeze check failed before {where}')


def stage_lock(*a, **k):
    _freeze('lock'); return _orig_stage_lock(*a, **k)


def stage_score(*a, **k):
    _freeze('score'); return _orig_stage_score(*a, **k)


def truth_go(*a, **k):
    _freeze('truth'); return _orig_truth_go(*a, **k)


def load_pw_net(path, cfg, C, mc):
    """(kernel, manifest) after the provenance checks of the module docstring."""
    import json
    from pwlib import models as PM
    path = Path(path); man = json.loads(path.with_name(path.stem + '.manifest.json').read_text()); bad = []
    if man['net_sha256'] != lock.sha256(path):
        bad.append('net hash differs from manifest')
    if man['contract_id'] != cfg['contract_id'] or contract_id(C.dir) != cfg['contract_id']:
        bad.append(f"contract {man['contract_id'][:12]} / {contract_id(C.dir)[:12]} != cfg {cfg['contract_id'][:12]}")
    if float(man['contract_J2']) != float(cfg['J2']) or float(C.cfg['J2']) != float(cfg['J2']):
        bad.append('different J2')
    if not set(man['train_sizes']) <= set(C.sizes):
        bad.append('train sizes not in the contract')
    if man['type'] != mc['type'] or man['family'] != mc['family']:
        bad.append(f"manifest type/family {man['type']}/{man['family']} != cfg {mc['type']}/{mc['family']}")
    if mc['type'] == 'pw_diff' and (not mc.get('sampler') or mc.get('sampler') != man.get('sampler')):
        bad.append(f"sampler: cfg {mc.get('sampler')} != manifest {man.get('sampler')} (the sampler check fixes it)")
    if bad:
        raise RuntimeError(f'{path}: ' + '; '.join(bad))
    k = PM.load(path, dict(type=man['model_type'], arch=man['arch'], sampler=man.get('sampler')), dxi.DEV)
    if getattr(k, 'hist', None) != 1:
        raise RuntimeError(f'{path}: hist != 1')
    return k, man


def kernel_of(cfg, name):
    mc = cfg['kernels'][name]
    if mc['type'] == 'n13':
        if name not in dxi._KERNELS:
            dxi._KERNELS[name] = n13.load(mc, cfg['contract_id'], cfg['J2'], dxi.HERE)
        return dxi._KERNELS[name]
    if mc['type'] not in PW_TYPES:
        return _orig_kernel_of(cfg, name)
    if name not in dxi._KERNELS:
        path = dxi.inh.resolve_from(dxi.HERE, mc['net']); sha = lock.sha256(path)
        if sha != mc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {mc["sha256"]}')
        C = Contract(dxi.inh.resolve_from(dxi.HERE, cfg['contract']), verify=False)
        k, man = load_pw_net(path, cfg, C, mc)
        dxi._KERNELS[name] = (k, sha)
    return dxi._KERNELS[name]


def selection_files(cfg):
    if not cfg.get('selection_dir'):
        if any(mc['type'] in PW_TYPES for mc in cfg['kernels'].values()):
            raise RuntimeError('cfg has pw kernels but no selection_dir (use pw.py dxicfg)')
        return []
    d = dxi.inh.resolve_from(dxi.HERE, cfg['selection_dir']).resolve()
    ck = d / 'check'
    return lk_dxi.selection_files(cfg) + sorted(f for f in (ck.iterdir() if ck.is_dir() else []) if f.is_file() and f.suffix in ('.json', '.npz') and '.tmp' not in f.name)


def n13_files(cfg):
    return [p for mc in cfg['kernels'].values() if mc['type'] == 'n13' for p in n13.bundle_files(mc, dxi.HERE)]


def lock_code(cfg, cfg_src):
    return sorted(set(_orig_lock_code(cfg, cfg_src) + [str(p) for p in selection_files(cfg)] + [str(p) for p in n13_files(cfg)]))


def install():
    dxi.kernel_of = kernel_of; dxi.lock_code = lock_code
    dxi.stage_lock = stage_lock; dxi.stage_score = stage_score; dxi.truth_go = truth_go; dxi.run_job = lk_dxi.run_job
    dxi.run_driven = n13.run_driven_dispatch(_orig_run_driven)
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


if __name__ == '__main__':
    install()
    sys.exit(dxi.main() or 0)
