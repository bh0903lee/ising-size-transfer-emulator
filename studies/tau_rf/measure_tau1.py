"""E4 pre-freeze measurement on the REAL contract 0 (PLAN.md r3 section 8; internal audit B1 / M2). GPU; writes only into
--scratch (never into OUT). Not part of the study's results.

  CUDA_VISIBLE_DEVICES=<g> python -B measure_tau1.py --scratch <dir> [--candidate AR4-RF9] [--iters 4000]

1. generate: the tau = 1 data with taurf.generate (the production code), wall time and peak host RSS, and the
   same-chain fractions (must all be 1.0 for the lock gate, same_chain_gate).
2. dyn data: split_m on the tau = 1 data (the dyn jobs' loader), peak RSS increment.
3. train: the training-data path of dstr.run_train on the tau = 1 data (Contract.training_data + chain_split) and ONE
   candidate of the recipe grid (lr 2e-3, --iters iterations, model seed 1) through the frozen train_candidate, plus its
   rollout-validation score at the tau = 1 lengths: wall times and peak host RSS (the numbers for cfg jobs.ram.plan_gb).
Writes <scratch>/measure_tau1.json and prints it.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import taurf  # noqa: E402
import dstr  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.kernels import chain_split, train_candidate, rollout_val_score  # noqa: E402


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); ap.add_argument('--candidate', default='AR4-RF9'); ap.add_argument('--iters', type=int, default=4000)
    a = ap.parse_args(argv); root = Path(a.scratch).resolve(); root.mkdir(parents=True, exist_ok=True)
    cfg = taurf.expand(json.loads((HERE / 'cfg.json').read_text())); taurf.recipe_check(cfg); o = dict(device=str(taurf.DEV), host=taurf.HOST, rss_start_gb=rss_gb())
    t0 = time.time(); taurf.generate(cfg, root, 1, say=lambda s: print(time.strftime('%T'), s, flush=True))
    cj = json.loads((root / 'contracts' / 'tau1' / 'contract.json').read_text())
    o.update(gen_s=time.time() - t0, rss_after_gen_gb=rss_gb(), same_trajectory_as_contract0=cj['same_trajectory_as_contract0'],
             same_chains_all_one=all(v == 1.0 for v in cj['same_trajectory_as_contract0'].values()))
    v = taurf.view(cfg, root, 1); sel = v['train']['selection']; C = Contract(v['contract'], verify=True)
    t0 = time.time(); ents, man = taurf.split_m(C, v['train']['train_sizes'], sel['val_frac'], sel.get('split_seed', 20261020)); o.update(split_m_s=time.time() - t0, rss_after_split_m_gb=rss_gb()); del ents
    C = Contract(v['contract'], verify=True); t0 = time.time()
    data = C.training_data(v['train']['train_sizes'], quench=v['train']['train_on_quench']); tr, va, _ = chain_split(data, sel['val_frac'], sel.get('split_seed', 20261020))
    o.update(data_split_s=time.time() - t0, rss_after_data_split_gb=rss_gb())
    fac = dstr.factory_of(dstr.struct_of(a.candidate)); t0 = time.time()
    m, rec = train_candidate(fac, tr, va, 2e-3, a.iters, 1, v['train']['quench_fraction'], sel.get('eval_every'), None)
    o.update(candidate=a.candidate, iters=a.iters, train_s=time.time() - t0, val_nll=rec['val_nll'], rss_after_train_gb=rss_gb())
    t0 = time.time(); r = rollout_val_score(m, va, sel['rollout'], 1); o.update(rollout_val_s=time.time() - t0, rollout_val_score=r['score'], rss_peak_gb=rss_gb())
    (root / 'measure_tau1.json').write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
