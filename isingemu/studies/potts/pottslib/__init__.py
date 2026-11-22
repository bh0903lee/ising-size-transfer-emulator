"""Second-system replication (2D q=3 Potts) of the matched-comparison and driven-protocol pipelines. Reuses, by
read-only import and unchanged:
  h2hlib (lib)                    gen/seed_of (RNG streams), kernels (stage_masks, train_kernel, heldout_nll,
                                  chain_split, train_candidate helpers, paired_nll_table, _edges, _cand_name),
                                  fssw (GP-FSS = fsslib/fss.py unchanged), eqcurve.EqCurve, stats,
                                  stationarity, score.score_eq / paired_ci / strat_resample, lock
  matched_comparison/h2h.py       gpfss_input
  driven_protocols/proto.py       schedule, cycle_areas, periodic_test, cycles_report, fit_tau, relax_predict,
                                  fss_t_predict, errors
Modules here
  sim       Potts heat-bath simulator, 2x2 block-count coarse variable (15 categories), |M|, energies
  emu       PottsEmu: the AR4-RF5 staged-output local model of the paper (coarse_emulator.Emu C4r5) adapted to the
            15-category coarse variable with exact S3 equivariance
  rollout   equilibrium curves / protocol runs for emulator and microscopic reference (same estimators for both)
  contract  same-system information contract (L <= 24 coarse trajectories), Contract object with the h2hlib interface
  select    checkpoint selection (rollout_val) - port of h2hlib.kernels.select_and_train
"""
import isingemu

isingemu.use('potts')
HERE = isingemu.path('studies/potts/pottslib')
H2H = isingemu.path('studies/matched_comparison')
H2HLIB = isingemu.path('lib/h2hlib')
PROTO = isingemu.path('studies/driven_protocols')
