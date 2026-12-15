"""N16 adapter: run the FROZEN studies/driven_xi/dxi.py (N8/N9/N12 runner, scorer, lock) unchanged with local kernels.

Usage (same stages and arguments as dxi.py):  python -B lk_dxi.py <stage> --cfg cfg_dxi.json --out OUT_dxi

What the adapter does to the imported dxi module (no file is edited):
  * dxi.kernel_of: a kernel whose cfg type is 'lk' (lklib LocalKernel) or 'lk_b0' (h2hlib ParamKernel(ar=4) refitted by
    lk.py) is loaded from its net + manifest (lk.py select): file sha256 == cfg sha256 == manifest net_sha256, manifest
    contract_id == cfg contract_id == id of the contract directory, J2 == cfg J2, train sizes within the contract,
    hist == 1. Any other type falls through to dxi's own kernel_of (C4r5 emulators, MPNN), unchanged.
  * dxi.LIBS gets this file, lk.py, lk_post.py, lklib/*.py, PLAN.md and cfg_lk.json, so they are hashed into LOCK.json
    with the predictions (dxi.lock_code also locks every net and its manifest, as for the emulators).
  * dxi.lock_code additionally locks the selection records directly (audit r1): <selection_dir>/SELECTION.json (its
    sha256 must equal cfg selection_sha256), GATE_TABLE.md, EXPANSION.json, every fit and gate record sel/*.json and every
    reference gate record ref/*.json.
  * dxi.run_job: NaN / inf in the recorded m, ec counts as a failure (GPU fault policy); lk_dxi_worker.sh quarantines a
    card after failures of 2 distinct jobs on it (lk_cards.py).
  * with env LK_FREEZE_STAGE=dxi (set by run_n16.sh / lk_dxi_worker.sh), the freeze is re-checked before the lock, before
    the truth stage and before scoring (internal audit r3 m7).
Role names stay those of dxi (emu_s<k> from cfg emu.seeds): cfg 'role_map' says which family each role is. dxi's
'seed_range' summary then spans different FAMILIES, not seeds; lk_post.py writes score_families.{json,md} with the roles
renamed and seed_range removed. dxi's own score.md and figures are not used (PLAN.md section 8).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lklib import frozen  # noqa: E402

sys.path.insert(0, str(frozen.DXI))
import dxi  # noqa: E402  (frozen; import only)
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402

LK_TYPES = ('lk', 'lk_b0')
EXTRA_LIBS = sorted([HERE / 'lk_dxi.py', HERE / 'lk.py', HERE / 'lk_post.py', HERE / 'lk_pair.py', HERE / 'lk_cards.py', HERE / 'PLAN.md', HERE / 'cfg_lk.json'] + list((HERE / 'lklib').glob('*.py')))
_orig_kernel_of = dxi.kernel_of
_orig_lock_code = dxi.lock_code
_orig_stage_lock = dxi.stage_lock
_orig_stage_score = dxi.stage_score
_orig_truth_go = dxi.truth_go
_orig_run_job = dxi.run_job


def run_job(cfg, out, j, token, *a, **k):
    """dxi.run_job plus the non-finite check of the GPU fault policy (docs/GPU_FAULT_POLICY.md): NaN / inf in the
    recorded m or ec of a model or truth job raises, so dxi records a failure on this card and never reruns the job
    there (dxi.worker / failed_cards). The S-mode records may be NaN by design (aliased modes) and are not checked."""
    import numpy as np
    arrs, run = _orig_run_job(cfg, out, j, token, *a, **k)
    bad = [q for q in ('m', 'ec') if q in arrs and not np.all(np.isfinite(np.asarray(arrs[q])))]
    if bad:
        raise RuntimeError(f"{j['id']}: non-finite values in {bad} on card {dxi.card_id()} (GPU fault policy: counted as a failure of this card)")
    return arrs, run


def _freeze(where):
    """Re-check the freeze (freeze_check.py dxi) before the lock, before truth starts and before scoring, when the
    production launcher asked for it (env LK_FREEZE_STAGE=dxi; internal audit r3 m7: the long-running driver process
    otherwise checked the freeze only when it started)."""
    import os
    st = os.environ.get('LK_FREEZE_STAGE')
    if st:
        import freeze_check
        if freeze_check.main(st) != 0:
            raise RuntimeError(f'freeze check failed before {where}')


def stage_lock(*a, **k):
    _freeze('lock'); return _orig_stage_lock(*a, **k)


def stage_score(*a, **k):
    _freeze('score'); return _orig_stage_score(*a, **k)


def truth_go(*a, **k):
    _freeze('truth'); return _orig_truth_go(*a, **k)


def load_lk_net(path, cfg, C):
    """(kernel, manifest) after the provenance checks listed in the module docstring."""
    import json
    import lk
    path = Path(path); man = json.loads(path.with_name(path.stem + '.manifest.json').read_text()); bad = []
    if man['net_sha256'] != lock.sha256(path):
        bad.append('net hash differs from manifest')
    if man['contract_id'] != cfg['contract_id'] or contract_id(C.dir) != cfg['contract_id']:
        bad.append(f"contract {man['contract_id'][:12]} / {contract_id(C.dir)[:12]} != cfg {cfg['contract_id'][:12]}")
    if float(man['contract_J2']) != float(cfg['J2']) or float(C.cfg['J2']) != float(cfg['J2']):
        bad.append('different J2')
    if not set(man['train_sizes']) <= set(C.sizes):
        bad.append('train sizes not in the contract')
    if bad:
        raise RuntimeError(f'{path}: ' + '; '.join(bad))
    k = lk.load_model(path, man)
    if getattr(k, 'hist', None) != 1:
        raise RuntimeError(f'{path}: hist != 1')
    return k, man


def kernel_of(cfg, name):
    mc = cfg['kernels'][name]
    if mc['type'] not in LK_TYPES:
        return _orig_kernel_of(cfg, name)
    if name not in dxi._KERNELS:
        path = dxi.inh.resolve_from(dxi.HERE, mc['net']); sha = lock.sha256(path)
        if sha != mc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {mc["sha256"]}')
        C = Contract(dxi.inh.resolve_from(dxi.HERE, cfg['contract']), verify=False)
        k, man = load_lk_net(path, cfg, C)
        want = 'lk' if mc['type'] == 'lk' else 'param'
        if man['type'] != want or man['family'] != mc['family']:
            raise RuntimeError(f'{name}: manifest type/family {man["type"]}/{man["family"]} != cfg {want}/{mc["family"]}')
        dxi._KERNELS[name] = (k, sha)
    return dxi._KERNELS[name]


def selection_files(cfg):
    """Selection records locked with the predictions; refuses if SELECTION.json is not the one named in the cfg."""
    if not cfg.get('selection_dir'):
        if any(mc['type'] in LK_TYPES for mc in cfg['kernels'].values()):
            raise RuntimeError('cfg has lk kernels but no selection_dir (use lk.py dxicfg)')
        return []
    d = dxi.inh.resolve_from(dxi.HERE, cfg['selection_dir']).resolve(); s = d / 'SELECTION.json'
    if lock.sha256(s) != cfg['selection_sha256']:
        raise RuntimeError(f'{s}: sha256 differs from cfg selection_sha256')
    return [s] + [p for p in (d / 'GATE_TABLE.md', d / 'EXPANSION.json') if p.exists()] + sorted((d / 'sel').glob('*.json')) + sorted((d / 'ref').glob('*.json'))


def lock_code(cfg, cfg_src):
    return sorted(set(_orig_lock_code(cfg, cfg_src) + [str(p) for p in selection_files(cfg)]))


def install():
    dxi.kernel_of = kernel_of; dxi.lock_code = lock_code
    dxi.stage_lock = stage_lock; dxi.stage_score = stage_score; dxi.truth_go = truth_go; dxi.run_job = run_job
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


if __name__ == '__main__':
    install()
    sys.exit(dxi.main() or 0)
