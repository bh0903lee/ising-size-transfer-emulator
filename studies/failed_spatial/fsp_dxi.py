"""E7 adapter: run the FROZEN studies/driven_xi/dxi.py (runner with the 2D <P_k> record, lock, truth, scorer)
unchanged with the local models that fail under driving, so that the N14 diagnostics (why_spatial/wsp.py) apply.

Why a re-run: the existing driven runs of these models (I9 protocol/MAIN_OUT for the parametric kernels m3 / m3c4, N3
ml_baselines/MAIN_OUT/i9 for the dilated ResNet) stored only m and ec per chain - no spectra, no configurations.

Usage (dxi stages):   python -B fsp_dxi.py <plan|small|emu|baseline|lock|truth|score|worker|driver|statuscheck> --cfg cfg.json --out OUT
       (this file):   python -B fsp_dxi.py addn16 --cfg cfg.json      add the gate-passing N16 families (once N16 has selected)
                      python -B fsp_dxi.py build --cfg cfg.json | pin --cfg cfg.json   N13 model roles from cfg models
                      python -B fsp_dxi.py freezelist --cfg cfg.json
                      python -B fsp_dxi.py freeze --cfg cfg.json --out FREEZE_MANIFEST.json   (refuses to overwrite)

What the adapter does to the imported dxi module (no file is edited; the pattern of local_kernel/lk_dxi.py):
  * dxi.kernel_of. cfg kernels[role] = {type, net, sha256, ...}; every type: file sha256 == cfg sha256, training
    contract == cfg contract_id == id of the contract directory, hist == 1.
      'fmodel' N13 nets (reference family AR4-RF5-retrain seeds 1-6; the final model chosen from N13 is added as one more
               cfg `models` entry, `fsp_dxi.py build` / `pin`): spatial_groups/sgr.load_fmodel (net / cfg / manifest hash,
               contract id, J2, key, seed, structure, full recipe, hist 1).
      'p2'     I5 AR4-RF5 checkpoints (not used by the r2 cfg): dxi's own kernel_of, unchanged.
      'param'  parametric kernel (h2hlib ParamKernel, ar 1 = 18 parameters 'm3', ar 4 = 22 parameters 'm3c4'):
               h2h.load_trained with its manifest (net hash, type, ar, contract id, J2, train sizes); the checkpoints are
               those of the I9 protocol study (dxi's own branch cannot pass `ar`, hence this branch).
      'mlb'    N3 baseline (dilated ResNet) by its N3 name `mlb_name`: mlb.load_net (manifest: net hash, contract id,
               J2, train sizes), forward chunk = the manifest's backend.fwd_chunk (the validated N3 path, 864 for
               dilres), architecture family == cfg, and on CUDA N3's declared runtime flags (numerics.check_runtime).
               (dxi's own 'mlb' branch loads net_<role>.pt, i.e. only roles literally named like the N3 net.)
      'lk', 'lk_b0'  N16 non-neural local kernels (added by `addn16` from N16's cfg_dxi.json, gate-passing families
               only): loaded by N16's own loader local_kernel/lk_dxi.load_lk_net (imported by path, unchanged; net hash,
               contract id, J2, train sizes, hist 1) and the manifest's type / family must equal the cfg.
  * dxi.run_driven -> spatial_groups/sgr.run_driven_g (N14b, imported by path): the frozen runner's arrays bit for
    bit plus the per-chain-group spectra SkG (cfg groups.G), for the group-level spatial intervals.
  * dxi.LIBS gets this file, fsp_post.py, PLAN.md, sgr.py, sgr_post.py and fmodel.py (hashed into LOCK.json with the predictions; dxi.lock_code also
    locks every net and its manifest, and ml_baselines/mlb.py + mlblib/*.py are in dxi.LIBS already). With N16 kernels
    dxi.lock_code also locks N16's selection records (lk_dxi.selection_files: SELECTION.json with the sha256 of the cfg,
    gate table, fit and gate records) and lk_dxi.py, lk.py, lklib/*.py.
Role names stay dxi's (emu_s<k>); cfg role_map says which family and model seed a role is. dxi's 'seed_range',
score.md and figures treat all roles as seeds of one family and are NOT used; fsp_post.py builds the comparison.
"""
import hashlib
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
import h2h  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

import importlib.util  # noqa: E402
SGR_PY = NEXT / 'spatial_groups' / 'sgr.py'
_sspec = importlib.util.spec_from_file_location('fsp_sgr', SGR_PY)
sgr = importlib.util.module_from_spec(_sspec); _sspec.loader.exec_module(sgr)   # N14b runner + fmodel loader (import only)
STUDY = [HERE / f for f in ('PLAN.md', 'fsp_dxi.py', 'fsp_post.py', 'tests_fsp.py', 'smoke_fsp.py', 'run_fsp.sh')]
EXTRA_LIBS = [p for p in [HERE / 'fsp_dxi.py', HERE / 'fsp_post.py', HERE / 'PLAN.md', SGR_PY, SGR_PY.with_name('sgr_post.py'), sgr.FMODEL_PY, sgr.DSTR_PY, sgr.WSP_PY, sgr.B1_INIT, sgr.ELIG_PY, sgr.RUNTIME_PY] if p.name != 'PLAN.md' or p.exists()]   # the study plan is not released; audit MINOR 5; Audit r2-B C-m02, C-B01
ANALYSIS = [NEXT / 'why_spatial' / 'wsp.py', NEXT / 'driven_xi' / 'FREEZE_MANIFEST.json']
_orig_kernel_of = dxi.kernel_of
_orig_lock_code = dxi.lock_code
_K = {}
LK_TYPES = ('lk', 'lk_b0')
LK_DIR = NEXT / 'local_kernel'
_LKD = []


def lk_dxi():
    """N16's adapter module (local_kernel/lk_dxi.py), imported by path and NOT installed (its kernel_of / lock_code are
    only called from here)."""
    if not _LKD:
        import importlib.util
        sp = importlib.util.spec_from_file_location('fsp_lk_dxi', LK_DIR / 'lk_dxi.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        _LKD.append(m)
    return _LKD[0]


def letters(s):
    """Letters-only spelling of a family name for wsp's file-name rule (digits spelt out)."""
    D = dict(zip('0123456789', ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')))
    return ''.join(D.get(c, c) for c in s if c.isalnum())


def kernel_of(cfg, name):
    mc = cfg['kernels'][name]
    if not mc.get('sha256'):
        raise RuntimeError(f'{name}: sha256 is null in the cfg (an N13 net that does not exist yet: run `fsp_dxi.py pin`)')
    if mc['type'] == 'p2':
        return _orig_kernel_of(cfg, name)
    if mc['type'] == 'fmodel':   # N13 nets (reference family AR4-RF5-retrain, final model): spatial_groups/sgr.load_fmodel checks
        if name not in _K:
            _K[name] = sgr.load_fmodel(cfg, name)
        return _K[name]
    if name not in _K:
        path = dxi.inh.resolve_from(dxi.HERE, mc['net']); sha = lock.sha256(path)
        if sha != mc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {mc["sha256"]}')
        C = Contract(dxi.inh.resolve_from(dxi.HERE, cfg['contract']), verify=False)
        if contract_id(C.dir) != cfg['contract_id']:
            raise RuntimeError(f"contract {C.dir} has id {contract_id(C.dir)}, cfg says {cfg['contract_id']}")
        if mc['type'] == 'param':
            k, prov = h2h.load_trained(dict(type='param', ar=mc['ar']), path, C)
            if not prov.get('headline'):
                raise RuntimeError(f'{name}: provenance not verified: {prov}')
            cid = prov['provenance']['contract_id']
        elif mc['type'] in LK_TYPES:
            k, man = lk_dxi().load_lk_net(path, cfg, C); want = 'lk' if mc['type'] == 'lk' else 'param'
            if man['type'] != want or man['family'] != mc['family']:
                raise RuntimeError(f'{name}: manifest type/family {man["type"]}/{man["family"]} != cfg {want}/{mc["family"]}')
            cid = man['contract_id']
        elif mc['type'] == 'mlb':
            mlb, NUM = dxi._mlb(); nm = mc['mlb_name']
            if path.name != f'net_{nm}.pt':
                raise RuntimeError(f'{name}: net file {path.name} is not net_{nm}.pt')
            man = json.loads(path.with_name(f'net_{nm}.manifest.json').read_text())
            if man['arch']['family'] != mc['arch_family'] or man['net_sha256'] != sha:
                raise RuntimeError(f'{name}: manifest family / net hash differ from cfg')
            k, man = mlb.load_net(path.parent, nm, C, chunk=int(man['backend']['fwd_chunk'])); cid = man['contract_id']
            if DEV == 'cuda':
                NUM.check_runtime()
        else:
            raise ValueError(f"{name}: unknown kernel type {mc['type']}")
        if cid != cfg['contract_id'] or getattr(k, 'hist', None) != 1:
            raise RuntimeError(f'{name}: training contract {cid} != {cfg["contract_id"]} or hist != 1')
        _K[name] = (k, sha)
    return _K[name]


def lock_code(cfg, cfg_src):
    """dxi's lock list + (with N16 kernels) N16's selection records and its loader code."""
    code = _orig_lock_code(cfg, cfg_src) + sgr.n13_lock_files(cfg) + sgr.n13_code_closure()   # Audit r2-B C-m02: dstr.LIBS closure   # + N13 cfg_effective / selection / bundle / train done records (audit MINOR 5)
    if any(mc['type'] in LK_TYPES for mc in cfg['kernels'].values()):
        code += [str(p) for p in lk_dxi().selection_files(cfg)] + [str(LK_DIR / 'lk_dxi.py'), str(LK_DIR / 'lk.py')] + [str(p) for p in sorted((LK_DIR / 'lklib').glob('*.py'))]
    return sorted(set(code))


def n16_state(cfg):
    """(exists, {family: kernel entry}) of the gate-passing families in N16's cfg_dxi.json."""
    p = dxi.inh.resolve_from(dxi.HERE, cfg['n16']['cfg_dxi'])
    if not p.exists():
        return False, {}
    n = json.loads(p.read_text())
    n16_selection_check(n)   # Audit final audit 12-05 (E7 section 4): the added set IS N16's small-system selection set
    return True, {mc['family']: dict(mc, _selection_dir=n['selection_dir'], _selection_sha256=n['selection_sha256'])
                  for mc in n['kernels'].values() if mc.get('type') in LK_TYPES and mc.get(cfg['n16']['include']) is True}   # r3b: N16's emulator role is not an N16 family


def n16_selection_check(n):
    """Audit final audit 12-05: N16's cfg_dxi.json must be the faithful copy of N16's small-system SELECTION.json, so the
    families E7 adds are the ones N16's gate chose on the training sizes, never a set picked from large-system failure:
    SELECTION.json hash == cfg_dxi selection_sha256; per N16 kernel gate_passed == SELECTION families[f].chosen.passed and
    net sha256 == SELECTION nets[f].sha256; every gate-passing SELECTION family is in cfg_dxi; the gate components are
    on sizes L <= 24 only (the N16 training sizes 16 / 24)."""
    sd = Path(n['selection_dir']); sd = sd if sd.is_absolute() else dxi.inh.resolve_from(dxi.HERE, n['selection_dir'])
    sp = sd / 'SELECTION.json'
    if not sp.exists() or lock.sha256(sp) != n['selection_sha256']:
        raise RuntimeError(f'N16 {sp}: missing or its sha256 differs from cfg_dxi selection_sha256')
    sel = json.loads(sp.read_text()); fam_sel = sel['families']
    big = [s for s in sel.get('active_components', {}) if int(str(s).lstrip('L')) > 24]
    if big:
        raise RuntimeError(f'N16 selection gate uses sizes {big} > 24 (not the small-system gate)')
    lk = {mc['family']: mc for mc in n['kernels'].values() if mc.get('type') in LK_TYPES}
    for f, mc in lk.items():
        if f not in fam_sel:
            raise RuntimeError(f'N16 family {f} of cfg_dxi.json is not in SELECTION.json')
        if mc.get('gate_passed') is not bool(fam_sel[f]['chosen']['passed']):
            raise RuntimeError(f'N16 family {f}: cfg_dxi gate_passed {mc.get("gate_passed")} != SELECTION passed {fam_sel[f]["chosen"]["passed"]}')
        if mc.get('sha256') != sel['nets'][f]['sha256']:
            raise RuntimeError(f'N16 family {f}: cfg_dxi net sha256 != SELECTION nets sha256')
    miss = sorted(f for f, v in fam_sel.items() if v['chosen']['passed'] and f not in lk)
    if miss:
        raise RuntimeError(f'N16 gate-passing families {miss} of SELECTION.json are missing from cfg_dxi.json')


def addn16(cfg_path):
    """Add every gate-passing N16 family as role emu_s<code_base + k> (k = 1, 2, ... in family-name order) with its net,
    hash and selection fields copied from N16's cfg_dxi.json; refuses to change an existing addition."""
    cfg_path = Path(cfg_path); cfg = json.loads(cfg_path.read_text()); ok, fams = n16_state(cfg)
    if not ok:
        print('N16 cfg_dxi.json does not exist yet: nothing added'); return 1
    if cfg['n16']['added']:
        if sorted(cfg['n16']['added']) != sorted(fams):
            raise RuntimeError(f"cfg already lists N16 families {cfg['n16']['added']} != gate-passing {sorted(fams)}")
        print('N16 families already added:', cfg['n16']['added']); return 0
    sels = {(v['_selection_dir'], v['_selection_sha256']) for v in fams.values()}
    if len(sels) > 1:
        raise RuntimeError('N16 kernels name different selection directories')
    for i, (fam, mc) in enumerate(sorted(fams.items()), 1):
        r = f"emu_s{cfg['n16']['code_base'] + i}"
        if r in cfg['kernels']:
            raise RuntimeError(f'{r} already used')
        cfg['kernels'][r] = {k: v for k, v in mc.items() if not k.startswith('_')}
        cfg['role_map'][r] = dict(family=f'N16-{fam}', view='lk' + letters(fam), seed=1); cfg['emu']['seeds'].append(cfg['n16']['code_base'] + i)
    if sels:
        cfg['selection_dir'], cfg['selection_sha256'] = next(iter(sels))
    cfg['n16']['added'] = sorted(fams); cfg_path.write_text(json.dumps(cfg, indent=1) + '\n'); print('added N16 families', sorted(fams)); return 0


def derive(cfg):
    """Roles of the N13 models (cfg models: {code, family, view, key, struct, seeds, net}) -> emu_s<100 code + seed>."""
    K, RM = {}, {}
    for m in cfg.get('models', {}).values():
        for s_ in m['seeds']:
            r = f"emu_s{100 * int(m['code']) + int(s_)}"
            K[r] = dict(type='fmodel', key=m['key'], seed=int(s_), struct=dict(m['struct']), net=m['net'].format(key=m['key'], seed=s_),
                        sha256=cfg.get('net_sha256', {}).get(f"{m['key']}_s{s_}"))
            RM[r] = dict(family=m['family'], view=m['view'], seed=int(s_))
    return K, RM


def build(cfg):
    """Replace the derived (fmodel) roles by derive(cfg); the hand-listed roles (kernels 11, 12, dilated ResNet 21-23, N16
    31+) stay."""
    for r in [r for r, mc in cfg['kernels'].items() if mc['type'] == 'fmodel']:
        cfg['kernels'].pop(r); cfg['role_map'].pop(r)
    K, RM = derive(cfg); cfg['kernels'].update(K); cfg['role_map'].update(RM)
    cfg['emu']['seeds'] = sorted(int(r[5:]) for r in cfg['kernels'])
    return cfg


def pin(cfg_path):
    cfg_path = Path(cfg_path); cfg = json.loads(cfg_path.read_text()); pins = cfg.setdefault('net_sha256', {}); n = 0; miss = []
    for m in cfg.get('models', {}).values():
        for s_ in m['seeds']:
            nk = f"{m['key']}_s{s_}"; p = dxi.inh.resolve_from(dxi.HERE, m['net'].format(key=m['key'], seed=s_))
            if pins.get(nk):
                if p.exists() and lock.sha256(p) != pins[nk]:
                    raise RuntimeError(f'{p}: file hash differs from the pinned {nk}')
                continue
            if sgr.n13_ready(cfg, m['key'], s_, p):   # audit MINOR 6: only a finished, verified N13 net
                pins[nk] = lock.sha256(p); n += 1
            else:
                miss.append(nk)
    cfg_path.write_text(json.dumps(build(cfg), indent=1) + '\n'); print(f'pinned {n} net hash(es); still missing: {miss}'); return 1 if miss else 0


def install(cfg=None):
    """kernel_of, lock_code and (with a cfg) the N14b group-recording runner (dxi.run_driven's arrays bit for bit + SkG)."""
    if cfg is not None:
        sgr.install_runner(cfg['groups']['G'])
    dxi.kernel_of = kernel_of; dxi.lock_code = lock_code
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


def check_cfg(cfg):
    roles = [f'emu_s{s}' for s in cfg['emu']['seeds']]; rm = cfg['role_map']; bad = []
    if sorted(roles) != sorted(cfg['kernels']) or sorted(roles) != sorted(rm):
        bad.append('kernels / role_map / emu.seeds do not list the same roles')
    if len({(e['view'], e['seed']) for e in rm.values()}) != len(rm):
        bad.append('duplicate (view, seed)')
    if len({e['family'] for e in rm.values()}) != len({e['view'] for e in rm.values()}):
        bad.append('family <-> view not one-to-one')
    bad += [f'{r}: view name must be letters only (wsp file-name rule)' for r, e in rm.items() if not e['view'].isalpha()]
    bad += [f'{r}: null sha256' for r, mc in cfg['kernels'].items() if mc['type'] != 'fmodel' and not mc.get('sha256')]
    K, RM = derive(cfg)
    if {r: mc for r, mc in cfg['kernels'].items() if mc['type'] == 'fmodel'} != K or any(cfg['role_map'].get(r) != e for r, e in RM.items()):
        bad.append('the N13 model roles differ from what `fsp_dxi.py build` derives from models')
    if cfg['chains'] % (3 * cfg['groups']['G']) or cfg['groups']['G'] < 8:
        bad.append('chains must be a multiple of 3 x groups.G and G >= 8 (N14b group record)')
    if cfg['reference_family'] not in {e['family'] for e in rm.values()}:
        bad.append('reference_family not among the roles')
    lk = sorted(e['family'][4:] for r, e in rm.items() if cfg['kernels'][r]['type'] in LK_TYPES)
    if lk != sorted(cfg.get('n16', {}).get('added', [])):
        bad.append('N16 roles differ from n16.added')
    if lk and not (cfg.get('selection_dir') and cfg.get('selection_sha256')):
        bad.append('N16 roles without selection_dir / selection_sha256')
    if bad:
        raise RuntimeError('cfg check failed: ' + '; '.join(bad))
    return rm


def _rel(p):
    """Manifest key: path relative to the project root (absolute for a file outside it, e.g. a test cfg)."""
    p = Path(p).resolve()
    return str(p.relative_to(P3.resolve())) if P3.resolve() in p.parents else str(p)


def freeze_list(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text()); install(cfg)
    return sorted({str(Path(p).resolve()) for p in STUDY + ANALYSIS + [Path(cfg_path)]} | {str(Path(p).resolve()) for p in dxi.lock_code(cfg, str(cfg_path))})


def freeze_check(manifest, cfg_path):
    """Number of files in the manifest. Warns unless the manifest lists every file of freeze_list with its current sha256
    (code / config pinning is advisory); raises unless the cfg passes check_cfg, is a production cfg (chains >= 1320, L 128, nboot >= 400), has no null net hash, and N16's
    selection exists with exactly its gate-passing families added."""
    cfg = json.loads(Path(cfg_path).read_text()); check_cfg(cfg)
    if cfg['chains'] < 1320 or cfg['emu']['L'] != 128 or cfg['nboot'] < 400:
        raise RuntimeError('not a production cfg')
    if any(not mc.get('sha256') for mc in cfg['kernels'].values()):
        raise RuntimeError('cfg has null net hashes (pin first)')
    if cfg.get('n13', {}).get('standin'):
        raise RuntimeError('n13.standin is a test setting')
    ok, fams = n16_state(cfg)
    if not ok:   # coordinator decision (2026-11-27): E7 is frozen only after N16's gate-passing set exists
        raise RuntimeError('N16 cfg_dxi.json does not exist yet: E7 waits for N16 selection (then run addn16)')
    if sorted(fams) != sorted(cfg['n16']['added']):
        raise RuntimeError(f"N16 has selected: gate-passing families {sorted(fams)} but the cfg adds {cfg['n16']['added']} (run addn16)")
    m = json.loads(Path(manifest).read_text())['files']
    miss = [_rel(p) for p in freeze_list(cfg_path) if _rel(p) not in m and Path(p).exists()]
    if miss:   # code / config pinning is advisory in the released code: warn and continue
        warnings.warn(f'not in the manifest: {miss}')
    key = lambda x: Path(x) if Path(x).is_absolute() else P3 / x
    bad = [x for x, h in m.items() if not key(x).exists() or hashlib.sha256(key(x).read_bytes()).hexdigest() != h]
    if bad:
        warnings.warn(f'files differ from the manifest: {bad}')
    return len(m)


def freeze(cfg_paths, dst):
    """One manifest for the cfg(s) of the study (cfg.json)."""
    import time
    dst = Path(dst)
    if dst.exists():
        raise RuntimeError(f'{dst} exists; refusing to overwrite')
    files = {}
    for cp in cfg_paths:
        check_cfg(json.loads(Path(cp).read_text())); files.update({_rel(p): lock.sha256(p) for p in freeze_list(cp) if Path(p).exists()})   # files not released are left out
    dst.write_text(json.dumps(dict(study='E7 failed_spatial', frozen_utc=time.strftime('%F %T', time.gmtime()), files=dict(sorted(files.items()))), indent=1) + '\n')
    print(f'{dst}: {len(files)} files')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'addn16':
        return addn16(argv[argv.index('--cfg') + 1])
    if argv and argv[0] == 'pin':
        return pin(argv[argv.index('--cfg') + 1])
    if argv and argv[0] == 'build':
        p = Path(argv[argv.index('--cfg') + 1]); p.write_text(json.dumps(build(json.loads(p.read_text())), indent=1) + '\n'); print('built', p); return 0
    if argv and argv[0] in ('freezelist', 'freeze'):
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--cfg', required=True, nargs='+'); ap.add_argument('--out')
        a = ap.parse_args(argv)
        if a.cmd == 'freezelist':
            print('\n'.join(sorted({f for c in a.cfg for f in freeze_list(c)}))); return 0
        return freeze(a.cfg, a.out)
    cfg = json.loads(Path(argv[argv.index('--cfg') + 1]).read_text()); check_cfg(cfg)
    install(cfg)
    if argv and argv[0] == 'driver':   # Audit r2-B C-B01: one driver per OUT (host pin + host-local process lock)
        return sgr.sgr_runtime.run_driver(argv, lambda: dxi.main(argv) or 0)
    return dxi.main(argv) or 0


if __name__ == '__main__':
    sys.exit(main())
