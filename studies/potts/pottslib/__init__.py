"""Second-system replication (2D q=3 Potts) of the I5 / I9 pipelines. Reuses, by read-only import and unchanged:
  studies/headtohead/h2hlib   gen/seed_of (RNG streams), kernels (stage_masks, train_kernel, heldout_nll,
                                  chain_split, train_candidate helpers, paired_nll_table, _edges, _cand_name),
                                  fssw (GP-FSS = shared/fss/fss.py unchanged), eqcurve.EqCurve, stats,
                                  stationarity, score.score_eq / paired_ci / strat_resample, lock
  studies/headtohead/h2h.py   gpfss_input
  studies/protocol/proto.py   schedule, cycle_areas, periodic_test, cycles_report, fit_tau, relax_predict,
                                  fss_t_predict, errors
Modules here
  sim       Potts heat-bath simulator, 2x2 block-count coarse variable (15 categories), |M|, energies
  emu       PottsEmu: the AR4-RF5 staged-output local model of the paper (studies/pilot2/p2.py::Emu C4r5) adapted to the
            15-category coarse variable with exact S3 equivariance
  rollout   equilibrium curves / protocol runs for emulator and microscopic reference (same estimators for both)
  contract  same-system information contract (L <= 24 coarse trajectories), Contract object with the h2hlib interface
  select    checkpoint selection (rollout_val, user decision 2026-10-15) - port of h2hlib.kernels.select_and_train
Nothing in the frozen folders is modified.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[2]
H2H = P3 / 'studies' / 'headtohead'
PROTO = P3 / 'studies' / 'protocol'
for _d in (H2H,):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
