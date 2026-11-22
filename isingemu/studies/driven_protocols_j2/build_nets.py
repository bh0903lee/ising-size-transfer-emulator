"""J2 variant: write net_<m>.pt + net_<m>.manifest.json for the selected checkpoint of every learned method, with the
frozen h2h.build_kernel (the same call the matched-comparison kernels stage makes first; it loads the selected
candidate from the selection cache, no retraining). The matched-comparison target rollouts (L64/L128 equilibrium,
quench) are not run for the J2 variant.
h2h = head-to-head (the matched-comparison script).
Usage: python build_nets.py TRAINING_OUT    (the matched-comparison output directory of one J2 contract)"""
import json
import sys
from pathlib import Path

import isingemu  # noqa: E402

isingemu.use('driven_protocols_j2')
import h2h  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402

out = Path(sys.argv[1]).resolve(); cfg = json.loads((out / 'cfg_effective.json').read_text()); C = Contract(out / 'contract')
for name, mc in cfg['methods'].items():
    k, info = h2h.build_kernel(name, mc, C, out / 'pred')
    print(name, json.dumps({x: info.get(x) for x in ('headline', 'contract_pure')}), (out / 'pred' / f'net_{name}.manifest.json').exists(), flush=True)
