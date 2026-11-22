import json
from pathlib import Path
from verify.common import results_root
ROOT = results_root()
SRC = 'baseline_tdgl/contract0/fit/fit.json'

def values():
    f = json.loads((ROOT / SRC).read_text())
    st = [v['rms'] for v in f['static']['residual_rms'].values()]
    q = f['kinetic']['quench_resid_rms']
    t = f['kinetic']['tau_resid_rms']
    ic = f['kinetic']['integrator_check']
    return {'tdgl.fit.static.min': dict(v=min(st), fmt='.1f'), 'tdgl.fit.static.max': dict(v=max(st), fmt='.1f'), 'tdgl.fit.quench.min': dict(v=min(q.values()), fmt='.1f'), 'tdgl.fit.quench.max': dict(v=max(q.values()), fmt='.1f'), 'tdgl.fit.tau.L24': dict(v=t['24'], fmt='.1f'), 'tdgl.fit.int.dlm2': dict(v=ic['dyn_mean_abs_dlm2_half_h'], fmt='.3f')}
