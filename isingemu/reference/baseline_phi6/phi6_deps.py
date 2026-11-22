"""Explicit read-only imports of the driven-protocol and estimator implementation (studies/driven_protocols, lib/h2hlib)."""
import sys
from pathlib import Path
import isingemu
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
isingemu.use('baseline_phi6')
import proto
from h2hlib.sim import gen, DEV
from h2hlib.stats import tau_int, split_rhat
from h2hlib.score import strat_resample, strat_halves


def dependency_files():
    files=[]
    for d in (HERE,)+tuple(isingemu.path(r) for r in ('studies/driven_protocols','studies/matched_comparison',
                                                      'lib/h2hlib','studies/temperature_gradient','lib','lib/fsslib')):
        files.extend(sorted(d.glob('*.py')))
    return sorted(set(files))
