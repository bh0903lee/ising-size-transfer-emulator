"""rf_match_j2: guarded entry to the FROZEN studies/ml_baselines/mlb.py for the receptive-radius arms (PLAN.md).

Usage:  python rf_mlb.py <stage> --cfg cfg_<task>.json --out OUT_<task> [mlb.py arguments]
  stages: select | build | i9roll | lock --task i9 | score --task i9 | invalidate --task i9  (I5 stages, decide, plan refused)

Order of operations (every stage):
  1. check_rf(our config only; no task file is read);
  2. for every stage except score: G1's bjplib.truthguard (same call as j2_mlb.main, installed here first so that j2_mlb
     finds it installed) and this study's rflib.guard_extra (G1 outputs = the radius-7 reference units, and the result
     files of this study's own outputs, cannot be opened), BEFORE any task file is read and before mlb is imported;
  3. rflib.register(): the 'femu' model family and the code-identity lists (rflib/__init__.py docstring);
  4. the G1 wrapper j2_mlb.main (config checks, GPU fault policy, divergence rule, family-subset lock / score) -> mlb.
Production checks (check_rf; configs without rf.smoke): arm a / ap / b with the architecture, noise grid and alias of
make_cfgs.py; contract run protocol_j2/C_OUT/s<k>, protocol run protocol_j2/I9_OUT_s<k>, method emu_s1; model seeds
1-3; protocols ['hyst'] (stage p200) or ['hystslow'] (stage p400); fwd_chunk 0; device cuda; no smoke overrides;
radius-7 reference = backbone_j2_potts/OUT_j2_s<k>/i9 with alias j<k>mpnn.
Stage p400 configs: select and build are refused (only their --check runs): the nets are the locked P = 200 nets copied by
rq.py seed.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rflib  # noqa: E402  (puts backbone_j2_potts on sys.path)
import bjplib  # noqa: E402
from bjplib import truthguard  # noqa: E402
from rflib import guard_extra  # noqa: E402

SMOKE_KEYS = ('selection_override', 'i9_eval_override', 'smoke_allow_external_integrity_failure')
ARMS = ('a', 'ap', 'b')
STAGES = dict(p200=['hyst'], p400=['hystslow'])


def _arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def _rel_next(p):
    q = Path(p) if Path(p).is_absolute() else (bjplib.MLB / p)
    return str(q.resolve().relative_to(bjplib.REPO.resolve()))


def cfgs_module():
    """This folder's make_cfgs.py, imported by path under a unique name (other folders on sys.path have a make_cfgs.py)."""
    if 'rf_make_cfgs' not in sys.modules:
        import importlib.util
        sp = importlib.util.spec_from_file_location('rf_make_cfgs', HERE / 'make_cfgs.py'); m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m); sys.modules['rf_make_cfgs'] = m
    return sys.modules['rf_make_cfgs']


def expected(arm, k):
    """(alias, arch, noise grid) of an arm (the values of make_cfgs.py; the tests assert both agree)."""
    M = cfgs_module()
    return M.ALIAS[arm].format(k=k), dict(M.ARCH[arm]), list(M.NOISE[arm])


def check_rf(cfg):
    """Study-specific checks of a config (pure: our config only). Returns (arm, contract seed, stage)."""
    rf = cfg.get('rf') or {}; k = int(cfg['i9_contract_seed']); arm = rf.get('arm'); stage = rf.get('stage')
    if rf.get('smoke'):
        if not (cfg.get('g1') or {}).get('smoke'):
            raise ValueError('rf.smoke needs g1.smoke (the G1 wrapper allows smoke overrides only then)')
        return arm, k, stage
    bad = []
    if arm not in ARMS or stage not in STAGES or k not in (0, 1, 2) or rf.get('contract') != k:
        raise ValueError(f'rf_mlb config check: arm {arm!r} / stage {stage!r} / contract {k} not a planned task')
    a, arch, noise = expected(arm, k)
    if _rel_next(cfg['i5_runs'][str(k)]) != f'studies/protocol_j2/C_OUT/s{k}' or set(cfg['i5_runs']) != {str(k)}:
        bad.append(f'i5 run is not protocol_j2/C_OUT/s{k}')
    if _rel_next(cfg['i9_run']) != f'studies/protocol_j2/I9_OUT_s{k}':
        bad.append(f'i9 run is not protocol_j2/I9_OUT_s{k}')
    if cfg.get('ref_method') != 'emu_s1':
        bad.append('ref_method must be emu_s1 (the AR4-RF5 emulator recipe)')
    if cfg['families'] != {a: arch} or rf.get('unit_alias') != a:
        bad.append(f'families must be {{{a}: {arch}}}')
    if list(cfg['noise_grid']) != noise or list(cfg['model_seeds']) != [1, 2, 3]:
        bad.append(f'noise grid must be {noise} and model seeds [1, 2, 3]')
    if list(cfg.get('i9_protocols') or []) != STAGES[stage]:
        bad.append(f'i9_protocols must be {STAGES[stage]} for stage {stage}')
    ex = cfg.get('exec') or {}
    if ex.get('fwd_chunk') != {a: 0} or ex.get('device') != 'cuda':
        bad.append('exec.fwd_chunk must be {alias: 0} and exec.device cuda')
    g = cfg.get('g1') or {}
    if float(g.get('expect_J2', -1)) != 0.5 or g.get('smoke'):
        bad.append('g1.expect_J2 must be 0.5 and g1.smoke absent')
    r7 = rf.get('ref_mpnn7') or {}
    if _rel_next(r7.get('base', '/')) != f'studies/backbone_j2_potts/OUT_j2_s{k}/i9' or r7.get('alias') != f'j{k}mpnn':
        bad.append('ref_mpnn7 must be backbone_j2_potts/OUT_j2_s<k>/i9 with alias j<k>mpnn')
    if (stage == 'p400') != bool(rf.get('stage1_out')):
        bad.append('stage1_out is set exactly for stage p400')
    bad += [f'{x} not allowed in production' for x in SMOKE_KEYS if cfg.get(x)]
    if bad:
        raise ValueError('rf_mlb config check: ' + '; '.join(bad))
    return arm, k, stage


def j2_runs(cfg):
    """External runs closed by the truth guard (Audit C4a): in production ALL six J2 = 0.5 runs, C_OUT/s0-2 and
    I9_OUT_s0-2 (results and pred trees of the other data sets are closed too; training reads only C_OUT/s<k>/contract);
    smoke configs: their own two runs."""
    k = str(cfg['i9_contract_seed']); r = lambda p: (Path(p) if Path(p).is_absolute() else (bjplib.MLB / p)).resolve()
    c5, c9 = r(cfg['i5_runs'][k]), r(cfg['i9_run'])
    if (cfg.get('rf') or {}).get('smoke'):
        return [c5, c9]
    return [c5.parent / f's{j}' for j in (0, 1, 2)] + [c9.parent / f'I9_OUT_s{j}' for j in (0, 1, 2)]


def install_guards(cfg, out, stage_name):
    """G1 truthguard (external runs: j2_runs) + this study's extra guard. Our config is the only file read."""
    runs = j2_runs(cfg)
    if not truthguard.state()['installed']:
        truthguard.install(bjplib.NEXT, ext_runs=runs, pred_closed=runs, log_dir=out, stage=f'j2:{stage_name}')
    guard_extra.install(HERE, rflib.G1, out, stage_name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cp = _arg(argv, '--cfg'); op = _arg(argv, '--out')
    if not cp or not op or not argv:
        raise SystemExit('usage: rf_mlb.py <stage> --cfg CFG --out OUT [...]')
    cfg = json.loads(Path(cp).read_text()); arm, k, stage = check_rf(cfg)
    if stage == 'p400' and argv[0] in ('select', 'build') and '--check' not in argv:
        raise SystemExit('stage p400 trains nothing: its nets are the locked P = 200 nets (rq.py seed)')
    out = Path(op).resolve(); out.mkdir(parents=True, exist_ok=True)
    if argv[0] != 'score':
        install_guards(cfg, out, argv[0] + (':check' if '--check' in argv else ''))
    rflib.register()
    import j2_mlb   # G1 wrapper (frozen with G1)
    return j2_mlb.main(argv)


if __name__ == '__main__':
    sys.exit(main())
