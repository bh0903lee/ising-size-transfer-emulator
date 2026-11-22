"""Shared library of the matched-comparison harness, reused by the temperature-gradient and driven-protocol studies.
h2h = head-to-head (matched comparison). Method names: M3 = 18-parameter local-logistic kernel, M3c4 = its
22-parameter four-stage variant, M4 = dynamic-scaling baseline (M3, M4 as in the quench study, reference/diag_quench).

Modules
  sim       microscopic heat-bath simulator (NN / diagonal J2, per-site temperature, clamped sites), coarse-graining,
            named RNG streams, time unit TAU.
  kernels   learned / parametric local kernels behind ONE stepping interface (FieldEmu wraps the coarse emulator's Emu
            without changing its weights; ParamKernel = the local-logistic M3 and its staged 4-colour variant M3c4), training and held-out NLL.
  rollout   rollout engines (kernel and microscopic) with arbitrary temperature schedules / fields, equilibrium curves
            (bitwise identical to coarse_emulator.curve for m2, m4), quench curves.
  stats     autocorrelation, split R-hat, ESS (copied from legacy_core/sim.py), moment estimators, bootstrap.
  fssw      wrapper around fsslib/fss.py (GP-FSS), unchanged.
  dynscale  wrapper around the quench study's fits.py (dynamic-scaling baseline M4), unchanged.
  lock      hash lock of predictions made before any truth exists.
  score     scorer with chain bootstrap.
"""
