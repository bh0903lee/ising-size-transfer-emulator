"""Loader for an N13 structure as main model (cfg main_model loader n13; kept for switching, not in force: the main model is C4r5): N13's contract-0 nets, loaded and rolled out exactly as N13 does.

Loader: N13's frozen studies/drive_structure/dstr.py, imported by path (never edited; the same way E7's
spatial_groups/sgr.load_fmodel does): dstr.model_kernel(N13 cfg_effective, N13 OUT, '<key>_s<seed>') - one consistent
bundle whose net.pt equals the selection record's chosen candidate (verify_model), manifest with this net's hash,
contract, key, structure, seed, recipe hash, train sizes, quench, and the train done record with the net / selection /
manifest / bundle hashes. Added here: the net path must be N13 OUT/pred/models/<key>_s<seed>/net.pt, its sha256 must
equal the pinned cfg hash, N13's contract id and J2 must equal ours, and (ar, rf, hist) must equal the pinned structure.

Runner for hist > 1: dstr.run_driven_h (N13's runner of its H2 drive rollouts: dxi.run_driven with the whole history
carried across segment cuts and checkpoints; bitwise dxi.run_driven(segmented=False), N13 tests). run_driven_dispatch
replaces dxi.run_driven in the N18 adapter: 'emu' with kernel.hist > 1 -> dstr.run_driven_h, everything else -> the
original dxi.run_driven (unchanged)."""
import importlib.util
import json
from pathlib import Path

from . import frozen

DSTR_PY = frozen.NEXT / 'drive_structure' / 'dstr.py'
_DSTR = []


def dstr():
    """N13's frozen dstr.py, imported by path (it imports dxi, h2h, h2hlib, fmodel, eligibility itself)."""
    if not _DSTR:
        sp = importlib.util.spec_from_file_location('pw_dstr', DSTR_PY); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); _DSTR.append(m)
    return _DSTR[0]


def resolve(p, base=frozen.PW):
    p = Path(p)
    return p if p.is_absolute() else (base / p).resolve()


def n13_out(spec, base=frozen.PW):
    return resolve(spec['n13_out'], base)


def net_path(spec, base=frozen.PW):
    return n13_out(spec, base) / 'pred' / 'models' / f"{spec['key']}_s{spec['seed']}" / 'net.pt'


def bundle_files(spec, base=frozen.PW):
    """Files that define one N13 net (for freeze and lock lists): the whole bundle directory as dstr.verify_model checks it
    (net.pt, net.manifest.json, selection.json, bundle.json, sel/* candidate cache), the train done record, N13
    cfg_effective.json."""
    o = n13_out(spec, base); d = o / 'pred' / 'models' / f"{spec['key']}_s{spec['seed']}"
    sel = sorted(f for f in (d / 'sel').iterdir() if f.is_file()) if (d / 'sel').is_dir() else []
    return [d / 'net.pt', d / 'net.manifest.json', d / 'selection.json', d / 'bundle.json'] + sel + [o / 'done' / f"train_{spec['key']}_s{spec['seed']}.json", o / 'cfg_effective.json']


def load(spec, contract_id, J2, base=frozen.PW):
    """(kernel, sha256). spec: dict(n13_out, key, seed, sha256, struct=dict(ar, rf, hist)); paths relative to base."""
    from h2hlib import lock
    o = n13_out(spec, base); path = net_path(spec, base); sha = lock.sha256(path); st = spec['struct']
    if spec.get('net') is not None and resolve(spec['net'], base) != path:
        raise RuntimeError(f"{spec['key']}_s{spec['seed']}: net path is not N13 OUT/pred/models/<key>_s<seed>/net.pt")
    if sha != spec['sha256']:
        raise RuntimeError(f'{path}: sha256 {sha} differs from the pinned cfg hash {spec["sha256"]}')
    ncfg = json.loads((o / 'cfg_effective.json').read_text())
    if ncfg['contract_id'] != contract_id or float(ncfg['J2']) != float(J2):
        raise RuntimeError(f"{path}: N13 contract / J2 differ from this cfg")
    k, sha2 = dstr().model_kernel(ncfg, o, f"{spec['key']}_s{spec['seed']}")
    if sha2 != sha or (k.emu.ar, k.emu.rf, k.emu.hist) != (st['ar'], st['rf'], st['hist']) or k.hist != st['hist']:
        raise RuntimeError(f"{path}: N13 loader returned another net / structure")
    return k, sha


def run_driven_dispatch(orig):
    """dxi.run_driven replacement: hist > 1 emulators -> dstr.run_driven_h (N13), else orig (frozen dxi.run_driven)."""
    def run_driven(kind, kernel, *a, **k):
        if kind == 'emu' and getattr(kernel, 'hist', 1) != 1:
            return dstr().run_driven_h(kind, kernel, *a, **k)
        return orig(kind, kernel, *a, **k)
    run_driven.pw_dispatch = True
    return run_driven
