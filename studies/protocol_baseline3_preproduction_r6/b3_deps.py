"""Explicit read-only imports of the existing protocol/estimator implementation."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
NEXT=HERE.parent
sys.dont_write_bytecode=True
for name in ('headtohead','inhomog','protocol'):
    sys.path.append(str(NEXT/name))
import proto
from h2hlib.sim import gen, DEV
from h2hlib.stats import tau_int, split_rhat
from h2hlib.score import strat_resample, strat_halves


def dependency_files():
    files=[]
    for d in (HERE,NEXT/'protocol',NEXT/'headtohead',NEXT/'headtohead/h2hlib',NEXT/'inhomog'):
        files.extend(sorted(d.glob('*.py')))
    # Follow project imports used by h2h/inh (read only, no output folders).
    for d in (NEXT/'pilot2',NEXT/'pilot2b',NEXT/'factorial',NEXT/'family'):
        if d.exists():
            files.extend(sorted(d.glob('*.py')))
    return sorted(set(files))
