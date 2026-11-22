"""Helper for the pre-freeze calibration only: generates the hystslow precal runs in reverse rep order, for a second
process running in parallel (same RNG labels and output names as precal_periodic.run, so files are identical whichever process writes them)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import isingemu  # noqa: E402

isingemu.use('driven_protocols')
import precal_periodic as P  # noqa: E402
import proto  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402

cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); reps = int(sys.argv[3]); ev = cfg['eval']
J2 = Contract(proto.inh.resolve_from(P.HERE, cfg['contract']), verify=False).cfg['J2']
for p in [x for x in P.periodic_protocols(cfg) if x['name'] == 'hystslow']:
    for r in reversed(range(reps)):
        f = out / f"precal_{p['name']}_L{P.L}_r{r}.npz"
        if f.exists():
            continue
        t0 = time.time(); d = proto.run_protocol('truth', None, P.L, p, ev['chains'], proto.burn_of(p, ev), f'precal|{r}', J2=J2)
        np.savez(f, **d); print(f.stem, f'{time.time() - t0:.0f}s', flush=True)
