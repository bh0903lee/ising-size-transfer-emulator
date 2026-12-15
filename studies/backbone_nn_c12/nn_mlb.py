"""backbone_nn_c12: guarded entry to the FROZEN studies/ml_baselines/mlb.py for the NN contracts 1 and 2.

Usage:  python nn_mlb.py <stage> --cfg cfg_nc<K>.json --out OUT_nc<K> [mlb.py arguments]
  stages: select | build | i9roll | lock --task i9 | score --task i9 | invalidate --task i9  (I5 stages, decide, plan refused)

This file only adds NN-specific checks of OUR config, then hands the arguments unchanged to the G1 wrapper
studies/backbone_j2_potts/j2_mlb.py (imported, not modified; frozen with G1), which
  * installs bjplib.truthguard for every stage except score BEFORE any task file is read and before mlb is imported
    (no reference file, no result file of the external runs, nothing under pred/ of the external runs can be opened),
  * checks the config (one contract seed; contract J2 == g1.expect_J2 = 0.0 here; the protocol run was made on the
    contract of the i5 run), refuses I5 stages and decide,
  * applies the GPU fault policy (non-finite outputs -> exit 77, retried on another card) and the divergence rule
    (bjplib/divergence.py: a candidate non-finite on two distinct cards is scored +inf; a unit fails only if every
    candidate of every noise level diverged -> lock / score by family subsets),
  * calls the frozen mlb.main.
Checks added here (they read only our config file, so they run before the guard without opening any task file):
  * production configs (nc.smoke absent): i5 run = studies/headtohead/MAIN_OUT/s<k>, i9 run =
    studies/protocol/REP_OUT_s<k>, k in {1, 2}; one family alias n<k>mpnn whose arch is the N3 MPNN
    (family mpnn, width 32, 7 steps, compile true); noise grid {0, 0.02}; model seeds 1, 2, 3; no i9_protocols subset
    (all ten protocols); no smoke overrides.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / 'backbone_j2_potts'
sys.path.insert(0, str(G1))
import bjplib  # noqa: E402  (G1 package: paths, truthguard)

N3_MPNN = dict(family='mpnn', width=32, steps=7, compile=True)
SMOKE_KEYS = ('selection_override', 'i9_eval_override', 'smoke_allow_external_integrity_failure', 'i9_protocols')


def _arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def _rel_next(p):
    """studies-relative path of a config path (mlb resolves relative paths from studies/ml_baselines)."""
    q = Path(p) if Path(p).is_absolute() else (bjplib.MLB / p)
    return str(q.resolve().relative_to(bjplib.REPO.resolve()))


def check_nc(cfg):
    """NN-specific checks of a config (pure: our config only). Returns the contract seed."""
    k = int(cfg['i9_contract_seed']); nc = cfg.get('nc') or {}
    if nc.get('smoke'):
        if not (cfg.get('g1') or {}).get('smoke'):
            raise ValueError('nc.smoke needs g1.smoke (the G1 wrapper allows smoke overrides only then)')
        return k
    bad = []
    if k not in (1, 2):
        bad.append(f'contract seed {k} not in (1, 2)')
    if _rel_next(cfg['i5_runs'][str(k)]) != f'studies/headtohead/MAIN_OUT/s{k}':
        bad.append(f'i5 run {cfg["i5_runs"][str(k)]} is not headtohead/MAIN_OUT/s{k}')
    if _rel_next(cfg['i9_run']) != f'studies/protocol/REP_OUT_s{k}':
        bad.append(f'i9 run {cfg["i9_run"]} is not protocol/REP_OUT_s{k}')
    if list(cfg['families']) != [f'n{k}mpnn'] or cfg['families'][f'n{k}mpnn'] != N3_MPNN:
        bad.append(f'families must be {{n{k}mpnn: {N3_MPNN}}}')
    if list(cfg['noise_grid']) != [0.0, 0.02] or list(cfg['model_seeds']) != [1, 2, 3]:
        bad.append('noise grid / model seeds differ from N3')
    if float((cfg.get('g1') or {}).get('expect_J2', -1)) != 0.0 or (cfg.get('g1') or {}).get('smoke'):
        bad.append('g1.expect_J2 must be 0.0 and g1.smoke absent')
    bad += [f'{x} not allowed in production' for x in SMOKE_KEYS if cfg.get(x)]
    if bad:
        raise ValueError('nn_mlb config check: ' + '; '.join(bad))
    return k


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cp = _arg(argv, '--cfg')
    if not cp:
        raise SystemExit('--cfg is required')
    check_nc(json.loads(Path(cp).read_text()))
    import j2_mlb   # G1 wrapper (frozen with G1): guard, checks, fault policy, frozen mlb
    return j2_mlb.main(argv)


if __name__ == '__main__':
    sys.exit(main())
