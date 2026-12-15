"""NUMERICAL adapter layer of N3 (Audit R3-03, 2026-10-19). Hashed into mlb.TRAIN_CODE and mlb.ROLL_CODE.

Everything between a job identity and the frozen numerical code that can change a number lives here (or in
models / serial / ckstate / resumable / roll_adapter), NOT in mlb.py (CLI, identities, queue, scoring) or ops.py (IO):
  * runtime options: the DECLARED precision / TF32 / determinism flags (part of every identity via backend()) and the
    ACTUAL runtime environment (torch / CUDA / cuDNN versions, GPU name, host; part of every checkpoint identity, so a
    resume on another host or with other flags is refused and the job restarts from step 0, recorded);
  * the kernel factory (architecture + noise + forward chunk), the training data / selection adapter around the frozen
    h2hlib.kernels.select_and_train, the overall noise choice, and the restore of a selected net's state.
Arguments are taken from the identity dicts themselves where possible, so the computation cannot silently differ from
what the identity says.
"""
import socket

import torch

from h2hlib.kernels import select_and_train
from h2hlib.sim import DEV

from .models import build
from .serial import torch_bytes

# Declared runtime flags (= the PyTorch defaults; the validated path, PREREGISTRATION_DRAFT.md 'execution backend').
# They are part of backend() and therefore of every candidate / net / rollout identity. On CUDA a production stage
# refuses to run if the actual flags differ (check_runtime); nothing here CHANGES a flag.
RUNTIME = dict(matmul_allow_tf32=False, cudnn_allow_tf32=True, float32_matmul_precision='highest', cudnn_deterministic=False,
               cudnn_benchmark=False, deterministic_algorithms=False, default_dtype='torch.float32')


def runtime_actual():
    return dict(matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32), cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                float32_matmul_precision=torch.get_float32_matmul_precision(), cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                cudnn_benchmark=bool(torch.backends.cudnn.benchmark), deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
                default_dtype=str(torch.get_default_dtype()))


def check_runtime():
    """Production stages on CUDA: the actual flags must equal the declared ones (cuDNN / TF32 flags do nothing on CPU,
    where only the default dtype and matmul precision are enforced)."""
    a = runtime_actual()
    keys = list(RUNTIME) if DEV.startswith('cuda') else ['float32_matmul_precision', 'default_dtype']
    bad = {k: (a[k], RUNTIME[k]) for k in keys if a[k] != RUNTIME[k]}
    if bad:
        raise RuntimeError(f'runtime flags differ from the declared ones (actual, declared): {bad}')
    return a


def env_ident():
    """Runtime environment that must match for an EXACT checkpoint resume (checkpoint identity only). Contains the host:
    cross-host resume is refused (not bitwise-tested; Audit re-audit 2026-10-19 section 7)."""
    d = dict(dev=DEV, torch=torch.__version__, host=socket.gethostname(), runtime=runtime_actual())
    if DEV.startswith('cuda') and torch.cuda.is_available():
        d.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return d


def fwd_chunk(exec_opts, family):
    """exec.fwd_chunk: an int for every family, or {family: int} (adopted per family, validate_chunk.py)."""
    c = exec_opts['fwd_chunk']
    return int(c.get(family, 0) if isinstance(c, dict) else c)


def backend(exec_opts, family):
    """Numerical backend of one family, recorded in every identity (train / selection / eval use the same one). Only
    DECLARED values (identities are recomputed by CPU --check processes, which must agree with the GPU job)."""
    return dict(fwd_chunk=fwd_chunk(exec_opts, family), device=str(exec_opts['device']), torch=torch.__version__, runtime=dict(RUNTIME))


def make_kernel(arch, chunk):
    k = build(arch); k.fwd_chunk = int(chunk); return k


def factory(arch, noise, chunk):
    a = dict(arch, noise=float(noise))
    return lambda: make_kernel(a, chunk)


def training_data(C, ts):
    return C.training_data(ts['train_sizes'], quench=ts['train_on_quench'])


def train_select(arch, noise, chunk, data, ts, seed, cache, only=None):
    """The frozen select_and_train for one noise level (only=(lr, iters): one candidate)."""
    kw = dict(only=only) if only is not None else {}
    return select_and_train(factory(arch, noise, chunk), data, ts['selection'], seed, quench_fraction=ts['quench_fraction'], cache=cache, **kw)


def choose_noise(per):
    """Overall choice over noise levels: minimum rollout_val score, exact ties -> smaller noise; non-finite = +inf."""
    return min(per.values(), key=lambda r: (r['score'], r['noise']))


def net_bytes(kmod):
    return torch_bytes(kmod.state_dict())


def load_state(arch, chunk, net_path):
    """Restore a selected net (architecture incl. noise from its manifest, forward chunk from the identity backend)."""
    k = make_kernel(arch, chunk)
    k.load_state_dict(torch.load(net_path, map_location=DEV)); k.eval()
    return k
