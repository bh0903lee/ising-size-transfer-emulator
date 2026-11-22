"""Shared utilities: device, named random streams, determinism, hashing, json io."""
import hashlib
import json
import math
import os

import numpy as np
import torch

DEV = os.environ.get('ISEMU_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
TC_NN = 2 / math.log(1 + math.sqrt(2))  # isotropic NN Ising, J = 1
TAU = 2  # sweeps per coarse frame / per emulator step (same as the output-structure pilot)


def stream_seed(*labels):
    """Seed of a named random stream (same construction as lib/legacy_core/sim.py and the output-structure pilot)."""
    return int.from_bytes(hashlib.sha256(repr(labels).encode()).digest()[:8], 'little') % (2 ** 62)


def make_gen(*labels, device=None):
    g = torch.Generator(device=device or DEV)
    g.manual_seed(stream_seed(*labels))
    return g


def set_determinism():
    """Deterministic kernels (conv backward, scatter). Call before building models."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha_tensor(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        return super().default(o)


def dump_json(obj, path):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, cls=_Enc)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------- atomic saves and fingerprints
def _tmp(path):
    path = str(path)
    return path + f'.tmp{os.getpid()}'


def atomic_torch_save(obj, path):
    """torch.save to a temporary file, then os.replace: an interrupted save never leaves a 'present' broken file."""
    tmp = _tmp(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_savez(path, **arrays):
    """np.savez via an open file handle (no '.npz' suffix games) + os.replace."""
    path = str(path)
    if not path.endswith('.npz'):
        raise ValueError('npz path must end with .npz')
    tmp = _tmp(path)
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def fingerprint(obj):
    """Stable sha256 (first 16 hex) of a json-serialisable object (sorted keys)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, cls=_Enc).encode()).hexdigest()[:16]


def assert_finite_T(T, what):
    T = np.asarray(T, float)
    if T.size == 0 or not np.all(np.isfinite(T)) or np.any(T <= 0):
        raise ValueError(f'non-finite or non-positive temperatures in {what}: {T}')
    return T
