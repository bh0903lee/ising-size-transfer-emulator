"""Family emulator package: one conditional coarse-grained emulator over a family of 2D lattice models.

Modules
  sim      microscopic heat-bath simulator (Ising NN + anisotropy + diagonal J2; optional 3-state Potts), exact enumeration
  systems  system family, train / interpolation / extrapolation splits, named random streams (trajectory IDs)
  data     coarse trajectory generation, small-size Tc reference, small-size moment summaries
  model    conditional C4r5 emulator (oracle code or amortised set encoder)
  train    end-to-end training across training systems
  evaluate large-L rollouts, same-size microscopic truth, chain bootstrap, prediction files
  fss_bridge  small-only GP-FSS (lib/fsslib/fss.py) per target system in the same prediction format
"""
import os

# Must be set before the first CUDA call for deterministic cuBLAS (see fam.util.set_determinism).
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
