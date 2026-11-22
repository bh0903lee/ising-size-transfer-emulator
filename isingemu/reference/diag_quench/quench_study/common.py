"""Shared helpers of the quench study: imports of the legacy core (lib/legacy_core: sim, jobs, calib), named RNG streams
(label 'b1'), the save trigger of resumable quench runs and cost accounting. The replay of the emulator's training data
(jobs.job_rep) uses the main stream ('train_data', seed) on purpose, so that the replayed model sees the same data.
Legend: main = the calibration study using lib/legacy_core."""
import hashlib, json, os, re, signal, sys, time
from pathlib import Path

import isingemu

isingemu.use('diag_quench')
DATA_ROOT = isingemu.data_path('')                       # config paths are relative to the data root
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402
import sim as S                                   # noqa: E402
import jobs as MJ                                 # noqa: E402
import calib as C                                 # noqa: E402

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


def load_json(path):
    return json.loads(Path(path).read_text())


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


def main_cfg(cfg):
    return json.loads(p3path(cfg['main_config']).read_text())


# ------------------------------------------------------------------------------------------------ RNG streams

STREAM = 'b1'


def stream(cfg, *labels):
    return S.stream_seed(cfg['root_seed'], STREAM, *labels)


def gen(cfg, *labels):
    """Named torch RNG stream of the quench study: (root seed, 'b1', purpose, ...)."""
    return S.make_gen(cfg['root_seed'], STREAM, *labels)


def np_rng(cfg, *labels):
    return np.random.default_rng(stream(cfg, *labels))


# ------------------------------------------------------------------------------------------------ save trigger + cost

class SaveFlag:
    """After SIGUSR1 the running chain writes a fresh checkpoint at its next save point (as zoo_recal/common.py)."""
    flag = False


def _on_usr1(signum, frame):
    SaveFlag.flag = True


def install_save_signal():
    signal.signal(signal.SIGUSR1, _on_usr1)


def due(last, every):
    return SaveFlag.flag or (time.time() - last > every)


COST = dict(chain_sweeps=0, site_sweeps=0, runs=0)


def add_cost(chains, sweeps, L):
    COST['chain_sweeps'] += int(chains * sweeps); COST['site_sweeps'] += int(chains * sweeps) * L * L; COST['runs'] += 1


def device_name():
    if S.DEV == 'cuda' and torch.cuda.is_available():
        return f"cuda:{os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {torch.cuda.get_device_name(0)}"
    return 'cpu'
