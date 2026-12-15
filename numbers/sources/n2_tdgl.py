"""N2 (stochastic Ginzburg--Landau, TDGL) small-system fit quality for the manuscript (07_confirmatory.tex
temperature-protocol result) -- audit/full_manuscript_20261106 R02.

Reads only studies/protocol_baseline2/MAIN_OUT/fit/fit.json. Residuals are standardized as
(model - target) / sqrt(target_SE^2 + model_SE^2 + practical_scale^2) (fit.py), i.e. in units of the tolerance scale.
The h vs h/2 integrator check is the smallest-size (L=8) quench only (fit.py dynamic convergence check).
"""
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
SRC = 'studies/protocol_baseline2/MAIN_OUT/fit/fit.json'


def values():
    f = json.loads((ROOT / SRC).read_text())
    st = [v['rms'] for v in f['static']['residual_rms'].values()]
    q = f['kinetic']['quench_resid_rms']; t = f['kinetic']['tau_resid_rms']; ic = f['kinetic']['integrator_check']
    return {
        'n2.fit.static.min': dict(v=min(st), fmt='.1f', src=f'{SRC} static.residual_rms (min over lm2, U4, ec, q2)'),
        'n2.fit.static.max': dict(v=max(st), fmt='.1f', src=f'{SRC} static.residual_rms (max over lm2, U4, ec, q2)'),
        'n2.fit.quench.min': dict(v=min(q.values()), fmt='.1f', src=f'{SRC} kinetic.quench_resid_rms (min over L=8,16,24)'),
        'n2.fit.quench.max': dict(v=max(q.values()), fmt='.1f', src=f'{SRC} kinetic.quench_resid_rms (max over L=8,16,24)'),
        'n2.fit.tau.L24': dict(v=t['24'], fmt='.1f', src=f'{SRC} kinetic.tau_resid_rms.24'),
        'n2.fit.int.dlm2': dict(v=ic['dyn_mean_abs_dlm2_half_h'], fmt='.3f', src=f'{SRC} kinetic.integrator_check.dyn_mean_abs_dlm2_half_h (L=8 quench)'),
    }
