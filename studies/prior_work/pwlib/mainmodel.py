"""The main model's identity: ONE cfg entry, cfg_pw.json 'main_model' (coordinator 2026-12-05: switching the main
structure = edit this entry, then `python -B pw_main.py sync`, which re-hashes the nets and rewrites every derived field).

  main_model = {key, loader, seeds, roles (dxi role per seed), sha256 {seed: net sha256} (pinned; written by sync), +
     loader 'h2h' (DESIGN_BRIEF s1, the design in force): the contract-0 C4r5 nets <pred_dir>/net_emu_s<seed>.pt
                  (key 'C4r5', hist 1; loaded by h2h.load_trained, provenance manifest verified; dxi kernel type p2);
     loader 'n13' (kept for a switch to an N13 structure): <n13_out>/pred/models/<key>_s<seed>/net.pt (N13 loader)}
  paths (pred_dir, n13_out) are relative to studies/local_kernel, as cfg 'refs'.
Derived (never edited by hand; `check` refuses any disagreement):
  cfg_pw.json   refs[<key>_s<seed>] = the seed's net; ref_spec[...] = loader, key, seed (+ struct for n13), sha256
                (a smoke cfg may hold a subset of refs)
  templates     emulators = one entry per seed (role, family <key>_s<seed>, kernel type p2 / n13, net relative to
                driven_xi, sha256); pw_groups = {key: [<key>_s<seed> ...]}; every pw_pairs side naming the main model = key
"""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                     # studies/prior_work
NEXT = HERE.parent
LK = NEXT / 'local_kernel'                                       # base of cfg_pw 'refs' / n13_out (lk.resolve)
DXI = NEXT / 'driven_xi'                                         # base of the dxi cfg paths
TEMPLATES = [HERE / 'cfg_dxi_A_template.json', HERE / 'cfg_dxi_B_template.json']


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def names(mm):
    return [f"{mm['key']}_s{int(s)}" for s in mm['seeds']]


def net_rel(mm, seed, base):
    """Path of the seed's net relative to `base` (LK for cfg_pw, DXI for dxi cfgs)."""
    if mm['loader'] == 'h2h':
        p = (LK / mm['pred_dir'] / f"net_emu_s{int(seed)}.pt").resolve()
    elif mm['loader'] == 'n13':
        p = (LK / mm['n13_out'] / 'pred' / 'models' / f"{mm['key']}_s{int(seed)}" / 'net.pt').resolve()
    else:
        raise ValueError(f"main_model loader {mm['loader']}")
    return os.path.relpath(p, base.resolve()), p


def h2h_manifest(mm, seed):
    """The C4r5 net's provenance manifest (h2h.load_trained verifies it at load; here: it must exist and name p2 C4r5)."""
    _, p = net_rel(mm, seed, LK); m = json.loads(p.with_name(p.stem + '.manifest.json').read_text())
    if m.get('type') != 'p2' or m.get('variant') != mm['key']:
        raise RuntimeError(f'{p}: manifest names {m.get("type")} {m.get("variant")}, not p2 {mm["key"]}')
    return m


def struct_of(mm, seed):
    m = json.loads((LK / mm['n13_out'] / 'pred' / 'models' / f"{mm['key']}_s{int(seed)}" / 'net.manifest.json').read_text())
    if m['key'] != mm['key'] or int(m['seed']) != int(seed):
        raise RuntimeError(f"N13 manifest of {mm['key']}_s{seed} names {m['key']}_s{m['seed']}")
    return dict(ar=int(m['ar']), rf=int(m['rf']), hist=int(m['hist']))


def derive(mm):
    """(refs, ref_spec, emulators, pw_groups) from the main_model entry (struct read from the N13 manifests)."""
    refs, spec, ems = {}, {}, []
    for s, role in zip(mm['seeds'], mm['roles']):
        n = f"{mm['key']}_s{int(s)}"; r, _ = net_rel(mm, s, LK); rd, _ = net_rel(mm, s, DXI); h = mm['sha256'][str(s)]
        refs[n] = r
        if mm['loader'] == 'h2h':
            h2h_manifest(mm, s)
            spec[n] = dict(loader='h2h', type='p2', variant=mm['key'], key=mm['key'], seed=int(s), sha256=h)
            ems.append(dict(family=n, role=role, type='p2', variant=mm['key'], net=rd, sha256=h,
                            note=f"main model {mm['key']} seed {s} (contract-0 net_emu_s{s}; cfg_pw.json main_model, derived by pw_main.py sync); "
                                 f"loaded by dxi's own kernel_of (type p2, h2h provenance check), hist 1. Path relative to studies/driven_xi"))
            continue
        dxi_out = os.path.relpath((LK / mm['n13_out']).resolve(), DXI.resolve()); st = struct_of(mm, s)
        spec[n] = dict(loader='n13', n13_out=mm['n13_out'], key=mm['key'], seed=int(s), struct=st, sha256=h)
        ems.append(dict(family=n, role=role, type='n13', n13_out=dxi_out, key=mm['key'], seed=int(s), struct=st, net=rd, sha256=h,
                        note=f"main model {mm['key']} seed {s} (cfg_pw.json main_model; derived by pw_main.py sync), loaded by N13's dstr.model_kernel "
                             f"(pwlib/n13.py), rolled out by N13's dstr.run_driven_h when hist > 1 (pw_dxi dispatch). Paths relative to studies/driven_xi"))
    return refs, spec, ems, {mm['key']: names(mm)}


def check(cfg, templates=None):
    """[] if cfg (and the given template dicts) agree with cfg['main_model'], else a list of problems."""
    mm = cfg.get('main_model'); bad = []
    if not mm:
        return ['cfg has no main_model entry']
    if len(mm['roles']) != len(mm['seeds']) or sorted(map(str, mm['seeds'])) != sorted(mm['sha256']):
        bad.append('main_model: roles / sha256 do not match seeds')
        return bad
    refs, spec, ems, grp = derive(mm)
    for n, r in cfg.get('refs', {}).items():
        if n not in refs or Path(r) != Path(refs[n]):
            bad.append(f'refs[{n}] is not derived from main_model')
    if not cfg.get('refs'):
        bad.append('no reference checkpoints')
    if cfg.get('ref_spec') != spec:
        bad.append('ref_spec differs from main_model (run pw_main.py sync)')
    for n in refs:
        _, p = net_rel(mm, n.rsplit('_s', 1)[1], LK)
        if not p.is_file() or _sha(p) != mm['sha256'][n.rsplit('_s', 1)[1]]:
            bad.append(f'{n}: net missing or sha256 differs from main_model.sha256')
    for name, t in (templates or {}).items():
        if t.get('emulators') != ems:
            bad.append(f'{name}: emulators differ from main_model (run pw_main.py sync)')
        if t.get('pw_groups') != grp:
            bad.append(f'{name}: pw_groups differ from main_model')
        fams = set(t.get('role_map', {}).values()) | set(grp)
        for a, b in t.get('pw_pairs', []):
            for x in (a, b):
                if x not in fams:
                    bad.append(f'{name}: pw_pairs names {x}, neither a family nor the main model {mm["key"]}')
    return bad


def load_templates():
    return {p.name: json.loads(p.read_text()) for p in TEMPLATES}


def sync(cfg_path, old_key=None):
    """Re-hash the nets of main_model and rewrite every derived field (cfg_pw refs / ref_spec, templates' emulators,
    pw_groups and the main-model side of pw_pairs). Returns the list of written files."""
    cfg_path = Path(cfg_path); cfg = json.loads(cfg_path.read_text()); mm = cfg['main_model']
    old = old_key or next(iter((cfg.get('ref_spec') or {}).values()), {}).get('key')
    mm['sha256'] = {str(s): _sha(net_rel(mm, s, LK)[1]) for s in mm['seeds']}
    refs, spec, ems, grp = derive(mm)
    cfg['refs'] = refs; cfg['ref_spec'] = spec
    cfg_path.write_text(json.dumps(cfg, indent=1) + '\n'); out = [str(cfg_path)]
    for p in TEMPLATES:
        t = json.loads(p.read_text()); t['emulators'] = ems; t['pw_groups'] = grp
        t['pw_pairs'] = [[mm['key'] if x in (old, mm['key']) else x for x in pr] for pr in t['pw_pairs']]
        p.write_text(json.dumps(t, indent=1) + '\n'); out.append(str(p))
    return out
