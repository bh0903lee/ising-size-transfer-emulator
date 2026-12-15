"""N7: write net_<m>.pt + net_<m>.manifest.json for the selected checkpoint of every learned method, with the FROZEN
h2h.build_kernel (the same call the I5 kernels stage makes first; it loads the (b)-chosen candidate from the selection
cache, no retraining). The I5 target rollouts (L64/L128 equilibrium, quench) are not run for N7.
Usage: python build_nets.py C_OUT/s<K>"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / 'headtohead'))
import h2h  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402

out = Path(sys.argv[1]).resolve(); cfg = json.loads((out / 'cfg_effective.json').read_text()); C = Contract(out / 'contract')
for name, mc in cfg['methods'].items():
    k, info = h2h.build_kernel(name, mc, C, out / 'pred')
    print(name, json.dumps({x: info.get(x) for x in ('headline', 'contract_pure')}), (out / 'pred' / f'net_{name}.manifest.json').exists(), flush=True)
