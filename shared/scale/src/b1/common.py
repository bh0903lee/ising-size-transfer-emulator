"""Shared paths, access guard, named RNG streams, resumable quench runs' save trigger and cost accounting for B1
(quench task with macroscopic observations only; see shared/scale/PREREGISTRATION_B1.md).

Read-only reuse (imported, never modified): shared/main/src (sim, jobs, calib). The pattern of the access guard, the
SIGUSR1 save trigger and the cost counter is adapted from shared/scale/src/a3c/common.py.

Access guard (installed by every worker through `install_guard(role)` before any data is touched):
  * large-size truth: any file whose name starts with 'tlq_' (or 'raw_tlq_') is READ only by the role 'analysis' (the truth
    job may re-read only its own checkpoint, *.ckpt) and WRITTEN only by the role 'tlq' (the truth job itself);
  * the held-out truth of other experiments (any 'tlarge_' file) is never opened by B1;
  * inside P3_Critical_Dynamics B1 writes only below shared/scale/out_b1*;
  * inside P3_Critical_Dynamics B1 reads only: its own code/configs/outputs (shared/scale/src, shared/scale/tests,
    shared/scale/config_b1*, shared/scale/out_b1*), shared/main/src, shared/main/config_main.json, the trained emulators
    and main-pipeline curves (shared/main/out_main/data/train_s*, curves_*), and the locked tc calibration inputs
    (shared/tc/out_tc/data/cal_*, ecal_*, tsm_*). Nothing else (no other experiment's results).
RNG: every B1 stream is S.make_gen(root_seed, 'b1', purpose, ...). The single deliberate exception is the replay of the
emulator's source training data (jobs.job_rep), which uses the main experiment's stream ('train_data', seed) on purpose,
so that M3 is trained on exactly the data the emulator saw."""
import hashlib, json, os, re, signal, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # shared/scale/src/b1
SRC = HERE.parent
SCALE = HERE.parents[1]                           # shared/scale
P3 = SCALE.parents[1]                             # repository root
MAIN = P3 / 'shared/main'
TC = P3 / 'shared/tc'
if str(MAIN / 'src') not in sys.path:
    sys.path.insert(0, str(MAIN / 'src'))
sys.dont_write_bytecode = True

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402
import sim as S                                   # noqa: E402  (shared/main/src/sim.py, unchanged)
import jobs as MJ                                 # noqa: E402  (shared/main/src/jobs.py, unchanged)
import calib as C                                 # noqa: E402  (shared/main/src/calib.py, unchanged)

# ------------------------------------------------------------------------------------------------ access guard

_ROLE = {'name': None}
_TRUTH_RE = re.compile(r'^(raw_)?tlq_')
_FOREIGN_TRUTH_RE = re.compile(r'tlarge_')
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_READ_OK = [  # (directory relative to P3, basename regex or None = anything below)
    ('shared/scale/src', None), ('shared/scale/tests', None), ('shared/main/src', None),
    ('shared/main/out_main/data', re.compile(r'^(train_s\d+\.(pt|json)|curves_[A-Za-z0-9]+\.(json|npz))$')),
    ('shared/tc/out_tc/data', re.compile(r'^(cal_[A-Za-z0-9]+_[A-Za-z0-9]+|ecal_emu\d+|tsm_[A-Za-z0-9]+)\.(json|npz)$')),
]


class AccessDenied(PermissionError):
    pass


def _rel(p, root):
    try:
        return Path(p).relative_to(root)
    except ValueError:
        return None


def _b1_writable(p):
    r = _rel(p, SCALE)
    return r is not None and len(r.parts) >= 2 and r.parts[0].startswith('out_b1')


def _p3_read_ok(p):
    r = _rel(p, P3)
    if r is None:
        return True
    parts = r.parts
    if not parts:
        return True
    if parts[0] == 'shared/scale' and len(parts) >= 2 and (parts[1].startswith('out_b1') or re.fullmatch(r'config_b1[A-Za-z0-9_]*\.json', parts[1])
                                                           or parts[1] in ('PREREGISTRATION_B1.md',)):
        return True
    if parts == ('shared/main', 'config_main.json') or parts in (('shared/scale',), ('shared/main',), ('shared/tc',)):
        return True
    for d, rx in _READ_OK:
        dp = tuple(d.split('/'))
        if parts[:len(dp)] == dp:
            if rx is None or len(parts) == len(dp):
                return True
            return len(parts) == len(dp) + 1 and bool(rx.match(parts[-1]))
    return False


def check_open(path, mode=None, flags=0, role=None):
    """Raise AccessDenied if opening `path` breaks the B1 access rules. Pure function (also used by the tests)."""
    role = _ROLE['name'] if role is None else role
    try:
        p = os.path.realpath(os.fsdecode(path))      # symlinks resolved (v1.1)
    except TypeError:
        return
    base = os.path.basename(p)
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool((flags or 0) & _WRITE_FLAGS)
    if _FOREIGN_TRUTH_RE.search(base):
        raise AccessDenied(f'B1 never opens the held-out truth of other experiments: {p}')
    if _TRUTH_RE.search(base) and os.path.basename(os.path.dirname(p)) not in ('logs', 'state'):   # job logs / markers are not truth
        if writing and role != 'tlq':
            raise AccessDenied(f'role {role!r} may not write large-size truth {p}; only the truth job (tlq) may')
        if not writing and role != 'analysis' and not (role == 'tlq' and base.endswith('.ckpt')):
            raise AccessDenied(f'role {role!r} may not read large-size truth {p}; only the B1 analysis job may (the truth job: its own checkpoint)')
    if writing:
        if _rel(p, P3) is not None and not _b1_writable(p):
            raise AccessDenied(f'B1 writes only under {SCALE}/out_b1*: {p}')
        return
    if not _p3_read_ok(p):
        raise AccessDenied(f'B1 may not read {p} (not on the read list of common.py)')


def _hook(event, args):
    if event == 'open' and args and args[0] is not None and not isinstance(args[0], int):
        check_open(args[0], args[1] if len(args) > 1 else None, args[2] if len(args) > 2 and isinstance(args[2], int) else 0)


def install_guard(role):
    """Install the process-wide audit hook (irreversible) and set the role of this process."""
    _ROLE['name'] = role
    if not _ROLE.get('installed'):
        _ROLE['installed'] = True
        sys.addaudithook(_hook)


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
    p = Path(rel)
    return p if p.is_absolute() else P3 / p


def main_cfg(cfg):
    return json.loads(p3path(cfg['main_config']).read_text())


# ------------------------------------------------------------------------------------------------ RNG streams

STREAM = 'b1'


def stream(cfg, *labels):
    return S.stream_seed(cfg['root_seed'], STREAM, *labels)


def gen(cfg, *labels):
    """Named torch RNG stream of B1: (root seed, 'b1', purpose, ...)."""
    return S.make_gen(cfg['root_seed'], STREAM, *labels)


def np_rng(cfg, *labels):
    return np.random.default_rng(stream(cfg, *labels))


# ------------------------------------------------------------------------------------------------ save trigger + cost

class SaveFlag:
    """After SIGUSR1 the running chain writes a fresh checkpoint at its next save point (as src/a3c/common.py)."""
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
