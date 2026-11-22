"""Shared helpers of the natural-variation recalibration study of the model zoo: helpers imported from the primary zoo package,
named RNG streams (label cfg['stream']), interruptible chain runs and cost accounting.
"""
import hashlib, json, os, re, signal, sys
from pathlib import Path

import isingemu

isingemu.use('diag_model_zoo')
DATA_ROOT = isingemu.data_path('')                       # config paths are relative to the data root
sys.dont_write_bytecode = True

from zoo_primary.common import S, MJ, C, cell_diagnostics, mixing_summary, bulk_ess   # noqa: E402,F401
import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

# ------------------------------------------------------------------------------------------------ access guard (disabled)

_ROLE = {'name': None}


class AccessDenied(PermissionError):
    pass


def check_open(path, mode=None, flags=0, role=None):
    """No-op: the released code does not restrict file access per job role."""
    return None


def install_guard(role):
    """Set the role of this process (no file-access hook is installed in the released code)."""
    _ROLE['name'] = role


def role():
    return _ROLE['name']


# ------------------------------------------------------------------------------------------------ io helpers

save_npz = MJ.save_npz
save_json = MJ.save_json
lens = MJ.lens
stack = MJ.stack
pack = MJ.pack


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def p3path(rel):
    """Config paths are relative to the data root unless absolute; paths starting with 'isingemu/' lie in the repository."""
    p = Path(rel)
    if p.is_absolute():
        return p
    return (isingemu.REPO if p.parts[:1] == ('isingemu',) else DATA_ROOT) / p


def load_json(path):
    return json.loads(Path(path).read_text())


def stream_label(cfg):
    return cfg.get('stream', 'a3p')


def gen(cfg, *labels):
    """Named RNG stream of the natural-variation recalibration: (root seed, 'a3p', purpose, ...)."""
    return S.make_gen(cfg['root_seed'], stream_label(cfg), *labels)


def stream(cfg, *labels):
    return S.stream_seed(cfg['root_seed'], stream_label(cfg), *labels)


# ------------------------------------------------------------------------------------------------ interruptible chains + cost

class _SaveEvery(float):
    """As zoo_primary/common.py: after SIGUSR1 the running chain writes a fresh checkpoint at its next save point."""
    flag = False

    def __lt__(self, other):
        return True if _SaveEvery.flag else float.__lt__(self, other)


def _on_usr1(signum, frame):
    _SaveEvery.flag = True


def install_save_signal():
    signal.signal(signal.SIGUSR1, _on_usr1)


COST = dict(chain_sweeps=0, site_sweeps=0, runs=0)


def run_group(cfg, sim, groups, chains, ln, ckpt, size):
    """Copy of zoo_primary/common.py::run_group (same call of sim.run_chains), with this study's save trigger and cost counter."""
    u = sim.unit_sweeps; stride = max(ln['stride'] // u, 1)
    m = S.run_chains(sim, groups * chains, ln['burn'] // u, ln['nrec'], stride, ckpt,
                     save_every=_SaveEvery(cfg.get('save_every_s', 240.)), group=chains)
    sw = groups * chains * ((ln['burn'] // u) + ln['nrec'] * stride) * u
    COST['chain_sweeps'] += int(sw); COST['site_sweeps'] += int(sw) * size * size; COST['runs'] += 1
    return [S.summarize(m[:, g * chains:(g + 1) * chains]) for g in range(groups)], m


def device_name():
    if S.DEV == 'cuda' and torch.cuda.is_available():
        return f"cuda:{os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {torch.cuda.get_device_name(0)}"
    return 'cpu'
