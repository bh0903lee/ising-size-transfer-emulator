"""E3 adapter: run the FROZEN studies/driven_xi/dxi.py (N8/N9/N12 runner, lock, truth, scorer) unchanged with
intervened samplers (crs.ColourCut) on N13-trained fmodel nets.

Usage (dxi stages):   python -B crs_dxi.py <plan|small|emu|baseline|lock|truth|score|worker|driver|statuscheck> --cfg cfg.json --out OUT
       (this file):   python -B crs_dxi.py build --cfg cfg.json          regenerate kernels / role_map / emu.seeds from models + arms
                      python -B crs_dxi.py pin --cfg cfg.json            fill net_sha256 for every net that exists, then build
                      python -B crs_dxi.py freezelist --cfg cfg.json     files a FREEZE_MANIFEST.json must list
                      python -B crs_dxi.py freeze --cfg cfg.json --out FREEZE_MANIFEST.json   (refuses to overwrite)

DESIGN IN THE CFG (r1). cfg['models'][name] = {key, struct {ar, rf, hist}, seeds, net (template with {key}, {seed})}: an
N13 net family (the AR4-RF5 retrain control, AR1-RF5, AR1-RF9; the final model chosen from N13 is added as one more
entry). cfg['arms'][name] = {code, view, model, cut}: code = fixed integer of the arm (role emu_s<100 code + seed>, so an
added arm never renumbers the others), view = letters-only family name for wsp, cut = crs.ColourCut spec or null
(the model's own sampler). Every arm runs on all seeds of its model. `build` derives kernels / role_map / emu.seeds;
check_cfg refuses a cfg whose derived part differs from what build would write.

What the adapter does to the imported dxi module (no file is edited; same pattern as local_kernel/lk_dxi.py):
  * dxi.kernel_of. kernels[role] = {type 'fmodel', key, seed, struct, net, sha256, [cut]}: FieldEmu(fmodel.FEmu(hist, rf,
    ar)) as dstr.factory_of. Checks: file sha256 == cfg sha256 == manifest net_sha256; manifest contract_id == cfg
    contract_id == id of the contract directory; J2; key, seed and (ar, rf, hist) == cfg; train_sizes == cfg
    train_sizes_required and train_on_quench True (the full I5 recipe, not a data arm); hist == 1. r3: loaded through
    spatial_groups/sgr.load_fmodel = N13's own frozen dstr.model_kernel (bundle / selection / done-record checks). A role whose type is
    not 'fmodel' falls through to dxi's own kernel_of. With a cut the loaded kernel is wrapped in crs.ColourCut after
    crs.selfcheck (dependence kept == intact sampler, bit for bit, on the run device).
  * dxi.run_driven -> spatial_groups/sgr.run_driven_g (N14b, imported by path): the frozen runner's arrays bit for
    bit plus the per-chain-group spectra SkG (cfg groups.G), so the short-range comparisons get group-level intervals.
  * dxi.LIBS gets crs.py, this file, crs_post.py, PLAN.md, factorial/fmodel.py and spatial_groups/sgr.py + sgr_post.py,
    so they are hashed into LOCK.json with the predictions (dxi.lock_code also locks every net and its manifest).
Role names stay dxi's (emu_s<k>); role_map says which (arm, model seed) a role is. dxi's 'seed_range', score.md and
figures treat the roles as seeds of one family and are NOT used; crs_post.py writes the E3 tables.
"""
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(NEXT / 'driven_xi'))
import dxi  # noqa: E402  (frozen; import only)
import torch  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.kernels import FieldEmu  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402
import crs  # noqa: E402
SGR_PY = NEXT / 'spatial_groups' / 'sgr.py'
_sspec = importlib.util.spec_from_file_location('crs_sgr', SGR_PY)
sgr = importlib.util.module_from_spec(_sspec); _sspec.loader.exec_module(sgr)   # N14b group-recording runner (import only)

FMODEL_PY = NEXT / 'factorial' / 'fmodel.py'
_spec = importlib.util.spec_from_file_location('crs_fmodel', FMODEL_PY)
fmodel = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fmodel)   # by path, as dstr.py
STUDY = [HERE / f for f in ('PLAN.md', 'crs.py', 'crs_dxi.py', 'crs_post.py', 'tests_crs.py', 'smoke_crs.py', 'run_crs.sh')]
EXTRA_LIBS = [p for p in [HERE / 'crs.py', HERE / 'crs_dxi.py', HERE / 'crs_post.py', HERE / 'PLAN.md', FMODEL_PY, SGR_PY, SGR_PY.with_name('sgr_post.py'), NEXT / 'drive_structure' / 'dstr.py',
              NEXT / 'why_spatial' / 'wsp.py', P3 / 'shared/scale' / 'src' / 'b1' / '__init__.py',   # audit MINOR 5
              sgr.ELIG_PY, sgr.RUNTIME_PY] if p.name != 'PLAN.md' or p.exists()]   # the study plan is not released; Audit r2-B C-m02, C-B01
ANALYSIS = [NEXT / 'why_spatial' / 'wsp.py', NEXT / 'driven_xi' / 'FREEZE_MANIFEST.json']
_orig_kernel_of = dxi.kernel_of
_K = {}


def net_path(mc):
    return dxi.inh.resolve_from(dxi.HERE, mc['net'])


def load_fmodel(cfg, name):
    """N13 nets: spatial_groups/sgr.load_fmodel (production: N13's own frozen dstr.model_kernel with bundle, manifest,
    recipe and done-record checks, plus the pinned hash; cfg n13.standin only in tests / smokes)."""
    return sgr.load_fmodel(cfg, name)


def kernel_of(cfg, name):
    if name not in _K:
        mc = cfg['kernels'][name]
        if mc.get('sha256') is None:
            raise RuntimeError(f'{name}: sha256 is null in the cfg (the net is another study\'s output: run `crs_dxi.py pin` once it exists)')
        base, sha = load_fmodel(cfg, name) if mc['type'] == 'fmodel' else _orig_kernel_of(cfg, name)
        cut = mc.get('cut')
        if cut:
            crs.selfcheck(base); base = crs.ColourCut(base, cut['mode'], cut.get('assign'))
        _K[name] = (base, sha)
    return _K[name]


def install(cfg=None):
    """kernel_of + (with a cfg) the N14b group-recording runner sgr.run_driven_g (dxi.run_driven's arrays bit for bit,
    plus the per-chain-group spectra SkG; cfg['groups']['G'])."""
    if cfg is not None:
        sgr.install_runner(cfg['groups']['G'])
    dxi.kernel_of = kernel_of
    if not getattr(dxi.lock_code, '_sgr', False):   # + N13 cfg_effective / selection / bundle / train done records (audit MINOR 5)
        dxi.lock_code = sgr.wrap_lock_code(sgr._orig['lock_code']); dxi.lock_code._sgr = True
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


def derive(cfg):
    """kernels, role_map, emu.seeds from cfg['models'] + cfg['arms'] (deterministic; see module docstring)."""
    K, RM, seeds = {}, {}, []
    for arm, a in cfg['arms'].items():
        m = cfg['models'][a['model']]
        for s in m['seeds']:
            code = 100 * int(a['code']) + int(s); r = f'emu_s{code}'; nk = f"{m['key']}_s{s}"
            k = dict(type='fmodel', key=m['key'], seed=int(s), struct=dict(m['struct']), net=m['net'].format(key=m['key'], seed=s),
                     sha256=cfg.get('net_sha256', {}).get(nk))
            if a.get('cut'):
                k['cut'] = dict(a['cut'])
            K[r] = k; RM[r] = dict(arm=arm, seed=int(s), model=a['model']); seeds.append(code)
    return K, RM, sorted(seeds)


def build(cfg):
    K, RM, seeds = derive(cfg); cfg['kernels'] = K; cfg['role_map'] = RM; cfg['emu'] = dict(cfg['emu'], seeds=seeds)
    return cfg


def check_cfg(cfg):
    """Design consistency: the derived part equals derive(models, arms); arm codes and views unique, views letters only;
    every cut arm has an intact arm (no cut) of the same model, so the intervention is compared on the same weights;
    cut specs are valid for the model's ar. Returns {(arm, seed): role}."""
    bad = []; K, RM, seeds = derive(cfg)
    if cfg.get('kernels') != K or cfg.get('role_map') != RM or cfg['emu'].get('seeds') != seeds:
        bad.append('kernels / role_map / emu.seeds differ from what `crs_dxi.py build` derives from models + arms')
    A = cfg['arms']
    if len({a['code'] for a in A.values()}) != len(A) or any(not 0 < int(a['code']) < 1000 for a in A.values()):
        bad.append('arm codes not unique / not in 1..999')
    if len({a['view'] for a in A.values()}) != len(A) or not all(a['view'].isalpha() for a in A.values()):
        bad.append('arm views not unique or not letters only (wsp file-name rule)')
    if cfg['chains'] % (3 * cfg['groups']['G']) or cfg['groups']['G'] < 8:
        bad.append('chains must be a multiple of 3 x groups.G and G >= 8 (N14b group record)')
    if any(max(m['seeds']) > 99 for m in cfg['models'].values()):
        bad.append('model seeds must be < 100')
    for n, a in A.items():
        if a['model'] not in cfg['models']:
            bad.append(f'arm {n}: unknown model'); continue
        if a.get('cut'):
            if not any(b['model'] == a['model'] and not b.get('cut') for b in A.values()):
                bad.append(f'arm {n}: no intact arm of model {a["model"]}')
            ar = cfg['models'][a['model']]['struct']['ar']
            if ar < 2:
                bad.append(f'arm {n}: cut on an ar-1 model')
            elif a['cut']['mode'] == 'rep':
                try:
                    crs.canonical(a['cut'].get('assign') or range(ar), ar)
                except ValueError as e:
                    bad.append(f'arm {n}: {e}')
            elif a['cut']['mode'] not in crs.MODES or a['cut'].get('assign'):
                bad.append(f'arm {n}: bad cut spec')
    for c in [cfg['contrasts']['primary']] + list(cfg['contrasts']['gap_fraction'].values()):
        if any(x not in A for x in c['num'] + c['den']):
            bad.append(f'contrast {c} names an unknown arm')
    if any(x not in A for pr in cfg['contrasts']['pairs'].values() for x in pr):
        bad.append('a pair contrast names an unknown arm')
    if bad:
        raise RuntimeError('cfg check failed: ' + '; '.join(bad))
    return {(e['arm'], e['seed']): r for r, e in RM.items()}


def pin(cfg_path):
    """Fill cfg['net_sha256'][<key>_s<seed>] from every net file that exists (never overwrites a pinned hash), then build."""
    cfg_path = Path(cfg_path); cfg = json.loads(cfg_path.read_text()); pins = cfg.setdefault('net_sha256', {}); n = 0; miss = []
    for m in cfg['models'].values():
        for s in m['seeds']:
            nk = f"{m['key']}_s{s}"; p = dxi.inh.resolve_from(dxi.HERE, m['net'].format(key=m['key'], seed=s))
            if pins.get(nk):
                if p.exists() and lock.sha256(p) != pins[nk]:
                    raise RuntimeError(f'{p}: file hash differs from the pinned {nk}')
                continue
            if sgr.n13_ready(cfg, m['key'], s, p):   # audit MINOR 6: only a finished, verified N13 net
                pins[nk] = lock.sha256(p); n += 1
            else:
                miss.append(nk)
    cfg_path.write_text(json.dumps(build(cfg), indent=1) + '\n')
    print(f'pinned {n} net hash(es); still missing: {miss}'); return 1 if miss else 0


def _rel(p):
    """Manifest key: path relative to the project root (absolute for a file outside it, e.g. a test cfg)."""
    p = Path(p).resolve()
    return str(p.relative_to(P3.resolve())) if P3.resolve() in p.parents else str(p)


def freeze_list(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text()); install(cfg)
    return sorted({str(Path(p).resolve()) for p in STUDY + ANALYSIS + [Path(cfg_path)]} | {str(Path(p).resolve()) for p in dxi.lock_code(cfg, str(cfg_path))})


def freeze_check(manifest, cfg_path):
    """Number of files in the manifest. Warns unless the manifest lists every file of freeze_list with its current sha256
    (code / config pinning is advisory); raises unless the cfg passes check_cfg, has no null net hash and is a production cfg (chains >= 1320, L 128, nboot >= 400)."""
    cfg = json.loads(Path(cfg_path).read_text()); check_cfg(cfg)
    if any(mc.get('sha256') is None for mc in cfg['kernels'].values()):
        raise RuntimeError('cfg has null net hashes (pin first)')
    if cfg['chains'] < 1320 or cfg['emu']['L'] != 128 or cfg['nboot'] < 400:
        raise RuntimeError('not a production cfg')
    if cfg.get('n13', {}).get('standin'):
        raise RuntimeError('n13.standin is a test setting')
    m = json.loads(Path(manifest).read_text())['files']; need = freeze_list(cfg_path)
    rel = _rel
    miss = [rel(p) for p in need if rel(p) not in m and Path(p).exists()]
    if miss:
        warnings.warn(f'not in the manifest: {miss}')
    bad = [x for x, h in m.items() if not (P3 / x).exists() or hashlib.sha256((P3 / x).read_bytes()).hexdigest() != h]
    if bad:
        warnings.warn(f'files differ from the manifest: {bad}')
    return len(m)


def freeze(cfg_path, dst):
    import time
    dst = Path(dst)
    if dst.exists():
        raise RuntimeError(f'{dst} exists; refusing to overwrite')
    cfg = json.loads(Path(cfg_path).read_text()); check_cfg(cfg)
    if any(mc.get('sha256') is None for mc in cfg['kernels'].values()):
        raise RuntimeError('cfg has null net hashes (pin first)')
    files = {_rel(p): lock.sha256(p) for p in freeze_list(cfg_path) if Path(p).exists()}   # files not released are left out
    dst.write_text(json.dumps(dict(study='E3 colour_resample', frozen_utc=time.strftime('%F %T', time.gmtime()), files=files), indent=1) + '\n')
    print(f'{dst}: {len(files)} files')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('build', 'pin', 'freezelist', 'freeze'):
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--cfg', required=True); ap.add_argument('--out')
        a = ap.parse_args(argv)
        if a.cmd == 'build':
            p = Path(a.cfg); p.write_text(json.dumps(build(json.loads(p.read_text())), indent=1) + '\n'); print('built', p); return 0
        if a.cmd == 'pin':
            return pin(a.cfg)
        if a.cmd == 'freezelist':
            print('\n'.join(freeze_list(a.cfg))); return 0
        return freeze(a.cfg, a.out)
    cfg = json.loads(Path(argv[argv.index('--cfg') + 1]).read_text()); check_cfg(cfg)
    install(cfg)
    if argv and argv[0] == 'driver':   # Audit r2-B C-B01: one driver per OUT (host pin + host-local process lock)
        return sgr.sgr_runtime.run_driver(argv, lambda: dxi.main(argv) or 0)
    return dxi.main(argv) or 0


if __name__ == '__main__':
    sys.exit(main())
