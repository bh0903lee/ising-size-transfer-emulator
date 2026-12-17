"""prior_work_v3 stage C adapter (PLAN.md s6): driven runs of the selected D net with DPM-Solver-v3 NFE 32 at L = 128 through
the FROZEN studies/driven_xi/dxi.py (runner, worker, lock), exactly as run A (studies/prior_work/OUT_dxi_A).

Usage:  python -B v3_dxi.py plan|emu|lock|statuscheck --cfg cfg_dxi_v3.json --out OUT/dxi
        python -B v3_dxi.py mkcfg            (writes cfg_dxi_v3.json from run A's cfg_effective.json; refuses to overwrite)
        Single card (lead decision 2026-12-13): the emu worker takes every period; v3_worker.sh refuses V3_DRIVE_P. If
        V3_DRIVE_P is set by hand it must be a non-empty subset of the cfg periods (else refused, Audit r1 V7); the lock
        (on the NAS, after the sha256-checked return) always requires all of them.
No truth stage and no score stage here: this study generates no truth; it reuses run A's (v3_score.py, after our lock).

What is done to the imported dxi module (no file is edited; the frozen N18 adapter pw_dxi is installed first, unchanged):
  * dxi.kernel_of: type 'v3_diff' (the only kernel of cfg_dxi_v3.json) -> the net of cfg_v3.json after
      - the v3 input binding (v3.verify: net, record, manifest, cfg_pw sha256; SELECTION.json names this net),
      - cfg sha256 == file sha256 == cfg_v3 net sha256, cfg sampler == cfg_v3 gate sampler (dpmv3_32),
      - the frozen N18 provenance checks (pw_dxi.load_pw_net: manifest net hash, contract id, J2, train sizes,
        type pw_diff / family D, hist 1; the manifest's own sampler is passed through, it is not used),
      - the EMS of v3.py (status done: net sha256 and EMS cfg in its meta);
    returns a v3lib V3Kernel with that EMS and the cfg_v3 solver options; every other type -> pw_dxi.kernel_of.
  * dxi.lock_code: pw_dxi.lock_code + the EMS file and record, the D record / manifest, cfg_v3.json, cfg_pw.json and the
    v3 code (dxi.LIBS gets v3_dxi.py, v3.py, v3_score.py, v3_freeze.py, v3_return.py, v3_cards.py, v3lib/*.py, PLAN.md, cfg_v3.json).
  * dxi.stage_lock: the v3 freeze check (v3.guard) first; dxi.truth_go and dxi.stage_score refuse.
  * dxi.run_job stays lk_dxi.run_job (non-finite m / ec = failure of the card), as installed by pw_dxi.
Before any stage the run cfg is checked against run A's cfg_effective.json (sha256 bound in cfg_v3 drive.reference_sha256):
every key equal except CHANGED (module constant). Opening run A's cfg_effective.json is not opening its truth.
"""
import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v3lib import frozen  # noqa: E402,F401
import pw_dxi  # noqa: E402  (frozen N18 adapter; install() only)
dxi = pw_dxi.dxi
import v3 as V3  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402

V3_TYPE = 'v3_diff'
CHANGED = ('name', 'rng_root', 'kernels', 'emulators', 'kernels_note', 'role_map', 'role_map_note', 'emu', 'pw_pairs', 'pw_pairs_note',
           'pw_groups', 'pw_groups_note', 'rng_root_note', 'estimated_budget_operator_stop', 'selection_dir', 'selection_sha256',
           'small_sizes', 'truth_sizes', 's_pairs', 's_pairs_small', 'plan', 'v3', '_v3_note')
EXTRA_LIBS = sorted([HERE / 'v3_dxi.py', HERE / 'v3.py', HERE / 'v3_score.py', HERE / 'v3_freeze.py', HERE / 'v3_return.py', HERE / 'v3_cards.py', HERE / 'PLAN.md', HERE / 'cfg_v3.json']
                    + list((HERE / 'v3lib').glob('*.py')))
_pw_kernel_of = pw_dxi.kernel_of
_pw_lock_code = pw_dxi.lock_code
_pw_stage_lock = pw_dxi.stage_lock


def resolve(p):
    return dxi.inh.resolve_from(dxi.HERE, p)


def v3_ctx(cfg):
    """(cfg_v3, cfg_pw, net record, v3 OUT) of the run cfg's 'v3' block (paths relative to driven_xi, as all dxi paths)."""
    c3, pwc = V3.load_cfg(resolve(cfg['v3']['cfg'])); rec = V3.verify(c3)
    return c3, pwc, rec, resolve(cfg['v3']['out'])


def reference_cfg(c3):
    """Run A's cfg_effective.json after its sha256 check (cfg_v3 drive.reference_sha256)."""
    d = Path(V3.rel(c3['drive']['reference_dir'])); f = d / 'cfg_effective.json'
    if V3.sha256(f) != c3['drive']['reference_sha256']['cfg_effective.json']:
        raise SystemExit(f'{f}: sha256 differs from cfg_v3 drive.reference_sha256')
    return json.loads(f.read_text())


def make_cfg(c3, cfgA):
    """The run cfg: run A's cfg with only the CHANGED keys replaced (one v3 role, new rng root, no small / truth jobs)."""
    dr = c3['drive']; n = c3['net']; role = dr['role']; seed = int(role.rsplit('_s', 1)[1])
    c = {k: copy.deepcopy(v) for k, v in cfgA.items() if k not in CHANGED}
    netp = os.path.relpath(V3.rel(n['path']).resolve(), dxi.HERE.resolve())
    c.update(name='N18 prior_work_v3 stage C (studies/prior_work_v3/PLAN.md s6): the selected D net with DPM-Solver-v3 NFE 32 under run A\'s periodic drive, L = 128',
             rng_root=dr['rng_root'], small_sizes=[], truth_sizes=[], s_pairs=[], s_pairs_small=[],
             kernels={role: dict(type=V3_TYPE, family=dr['family'], net=netp, sha256=n['sha256'], sampler=c3['gate']['sampler'],
                                 candidate=f"{n['name']} + DPM-Solver-v3 NFE {V3.VK.parse(c3['gate']['sampler'])[1]}", gate_passed=None, best_attempted=True)},
             emu=dict(L=cfgA['emu']['L'], seeds=[seed]), role_map={role: dr['family']},
             v3=dict(cfg=os.path.relpath((HERE / 'cfg_v3.json').resolve(), dxi.HERE.resolve()), out=os.path.relpath((HERE / 'OUT').resolve(), dxi.HERE.resolve())),
             _v3_note='derived by v3_dxi.py mkcfg from run A cfg_effective.json (every key except v3_dxi.CHANGED identical, checked before every stage); '
                      'small_sizes / truth_sizes empty: run A\'s small systems, baselines and truth are reused at scoring (v3_score.py); gate_passed is '
                      'filled in the report from OUT/gate (the gate runs in parallel, regardless)')
    return c


def check_cfg(cfg, c3, cfgA):
    bad = sorted(k for k in set(cfg) | set(cfgA) if k not in CHANGED and cfg.get(k, '<absent>') != cfgA.get(k, '<absent>'))
    if bad:
        raise SystemExit(f'run cfg differs from run A outside the allowed keys: {bad}')
    want = make_cfg(c3, cfgA)
    if cfg != want:
        raise SystemExit('run cfg differs from v3_dxi.make_cfg(cfg_v3, run A) (regenerate with mkcfg only before the run)')
    if [m['type'] for m in cfg['kernels'].values()] != [V3_TYPE] or cfg['truth_sizes'] or cfg['small_sizes']:
        raise SystemExit('run cfg must hold exactly one v3_diff kernel and no truth / small jobs')


def kernel_of(cfg, name):
    mc = cfg['kernels'][name]
    if mc['type'] != V3_TYPE:
        return _pw_kernel_of(cfg, name)
    if name not in dxi._KERNELS:
        c3, pwc, rec, out3 = v3_ctx(cfg); path = resolve(mc['net'])
        if mc['sha256'] != c3['net']['sha256'] or path.resolve() != V3.rel(c3['net']['path']).resolve() or mc['sampler'] != c3['gate']['sampler']:
            raise RuntimeError(f'{name}: kernel cfg does not match cfg_v3 (net / sha256 / sampler)')
        sha = lock.sha256(path)
        if sha != mc['sha256']:
            raise RuntimeError(f'{path}: sha256 {sha} differs from cfg {mc["sha256"]}')
        man = json.loads(path.with_name(path.stem + '.manifest.json').read_text())
        C = Contract(resolve(cfg['contract']), verify=False)
        pw_dxi.load_pw_net(path, cfg, C, dict(type='pw_diff', family='D', sampler=man.get('sampler')))    # frozen provenance checks
        if V3.ems_status(c3, out3) != 'done':
            raise RuntimeError('EMS missing or stale (v3.py ems first)')
        k = V3.load_net(c3, rec, mc['sampler'], out3)
        if getattr(k, 'hist', None) != 1:
            raise RuntimeError(f'{path}: hist != 1')
        dxi._KERNELS[name] = (k, sha)
    return dxi._KERNELS[name]


def v3_files(cfg):
    c3, _, _, out3 = v3_ctx(cfg); n = c3['net']
    return [V3.ems_file(out3), out3 / 'ems' / 'ems_D_s2.json', V3.rel(n['record']), V3.rel(n['manifest']), V3.rel(c3['pw_cfg'])]


def lock_code(cfg, cfg_src):
    return sorted(set(_pw_lock_code(cfg, cfg_src) + [str(Path(p).resolve()) for p in v3_files(cfg)]))


def stage_lock(*a, **k):
    V3.guard(); return _pw_stage_lock(*a, **k)


def _refuse(*a, **k):
    raise RuntimeError('prior_work_v3 generates no truth and scores with v3_score.py (run A truth, after our lock)')


def install():
    pw_dxi.install()
    dxi.kernel_of = kernel_of; dxi.lock_code = lock_code; dxi.stage_lock = stage_lock
    dxi.truth_go = _refuse; dxi.stage_score = _refuse
    for p in EXTRA_LIBS:
        if p not in dxi.LIBS:
            dxi.LIBS.append(p)
    return dxi


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['mkcfg']:
        c3, _ = V3.load_cfg(HERE / 'cfg_v3.json'); f = HERE / c3['drive']['cfg']
        if f.exists():
            raise SystemExit(f'{f} exists: refused')
        f.write_text(json.dumps(make_cfg(c3, reference_cfg(c3)), indent=1)); print('wrote', f); return 0
    if not argv or argv[0] not in ('plan', 'emu', 'lock', 'statuscheck'):
        raise SystemExit('stages: plan | emu | lock | statuscheck | mkcfg')
    cf = Path(argv[argv.index('--cfg') + 1]); cfg = json.loads(cf.read_text()); c3, _, _, out3 = v3_ctx(cfg)
    check_cfg(cfg, c3, reference_cfg(c3))
    if argv[0] in ('emu', 'lock'):
        V3.guard()
        if V3.ems_status(c3, out3) != 'done':
            print('EMS not done: nothing to run yet'); return 2
    install()
    if argv[0] == 'emu':
        only = only_periods(cfg)
        if only is not None:                 # manual use only (validated subset); lock and score always see all jobs
            _jobs = dxi.jobs
            dxi.jobs = lambda c, drop=None: [j for j in _jobs(c, drop) if j['P'] in only]
        out = Path(argv[argv.index('--out') + 1]); rec_ems_used(out, c3, out3, only)
    return dxi.main(argv) or 0


def only_periods(cfg=None):
    """V3_DRIVE_P (manual use only; never set by the launchers): None if unset, else a validated non-empty subset of the
    periods of the run cfg (an unknown period such as 16000, a duplicate or junk is refused, V7)."""
    v = os.environ.get('V3_DRIVE_P', '').strip()
    if not v:
        return None
    try:
        ps = [int(x) for x in v.replace(',', ' ').split()]
    except ValueError:
        raise SystemExit(f'V3_DRIVE_P={v!r}: not a list of periods')
    cfg = cfg if cfg is not None else json.loads((HERE / 'cfg_dxi_v3.json').read_text()); have = [r['P'] for r in cfg['periods']]
    if not ps or len(set(ps)) != len(ps) or not set(ps) <= set(have):
        raise SystemExit(f'V3_DRIVE_P={v!r}: must be distinct periods of the run cfg {have}')
    return sorted(ps)


def rec_ems_used(out, c3, out3, only):
    """OUT/dxi/ems_used/<host>_<pid>.json: the EMS sha256 this driven worker loads (checked again at the NAS merge, v3_mirror.sh)."""
    import socket
    import time
    d = Path(out) / 'ems_used'; d.mkdir(parents=True, exist_ok=True)
    V3.put(d / f'{socket.gethostname()}_{os.getpid()}.json', json.dumps(dict(host=socket.gethostname(), utc=time.strftime('%F %T', time.gmtime()), pid=os.getpid(),
        ems_sha256=V3.sha256(V3.ems_file(out3)), ems_sidecar_sha256=V3.sha256(V3.ems_side(out3)), net_sha256=c3['net']['sha256'], periods=only,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')), indent=1))


if __name__ == '__main__':
    sys.exit(main())
