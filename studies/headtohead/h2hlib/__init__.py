"""Shared library of the head-to-head harness (I5), reused by studies/inhomog (I8) and studies/protocol (I9).

Modules
  sim       microscopic heat-bath simulator (NN / diagonal J2, per-site temperature, clamped sites), coarse-graining,
            named RNG streams, time unit TAU.
  kernels   learned / parametric local kernels behind ONE stepping interface (FieldEmu wraps pilot2's Emu without
            changing its weights; ParamKernel = B1's M3 and a staged 4-colour variant), training and held-out NLL.
  rollout   rollout engines (kernel and microscopic) with arbitrary temperature schedules / fields, equilibrium curves
            (bitwise identical to pilot2's p2.curve for m2, m4), quench curves.
  stats     autocorrelation, split R-hat, ESS (copied from shared/main/src/sim.py), moment estimators, bootstrap.
  fssw      wrapper around shared/fss/fss.py (GP-FSS), unchanged.
  dynscale  wrapper around shared/scale/src/b1/fits.py (dynamic-scaling baseline M4), unchanged.
  lock      hash lock of predictions made before any truth exists.
  score     scorer with chain bootstrap.
"""
