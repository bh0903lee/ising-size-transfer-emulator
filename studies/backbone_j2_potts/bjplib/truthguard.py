"""Reference-data guard for production stages (training, selection, rollouts, lock).

The reference (microscopic truth) of the J2 and Potts tasks already exists on disk, so 'lock before the reference is
generated' cannot be the protection here. Instead every production stage of G1 runs with a Python audit hook that
REFUSES to open
  (a) any file with a path component named 'truth' anywhere under studies (truth/*.npz, pilot files, ...), except
      TRUTH_MANIFEST.json (hash list + completion time, no values; mlb's lock stage records its time stamp);
  (b) the result files of the external runs named by the config: score.json, score.md, decision.json,
      prereg_decision.json, prereg_decision.md, SCORE_BINDING.json;
  (c) anything with a path component 'pred' inside the external runs named by the config (the emulator's checkpoints
      and predictions, the classical baselines' predictions, evaluation grids, and copies under work/invalidated/);
  (d) calibration and decision files that carry reference-derived information, anywhere under studies: any path
      component starting with 'precal', any file whose name contains 'decision' (case-insensitive).
A refused open raises PermissionError and is appended to <out>/guard_refused.jsonl; every guarded process appends one
line to <out>/guard_runs.jsonl (stage, pid, opens checked, refused, subprocesses started). The score stage is the only
stage that runs without the guard, and it requires our own LOCK.json to verify first.
SCOPE (internal audit m1): the hook sees Python-level opens (open, io, os.open, numpy / torch loaders that open through
Python). Wrappers installed together with the hook also cover os.open with dir_fd (the name is resolved against the
directory of the descriptor), torch.from_file and torch.UntypedStorage.from_file. NOT covered: C-level IO that
bypasses Python (ctypes fopen, C extensions opening files themselves) and child processes (they do not inherit the
hook); every subprocess a guarded stage starts is recorded (torch.compile starts compiler and worker processes).
No production code of G1 uses any uncovered path; on a production copy there is no reference file at all.
Bytes paths are decoded (os.fsdecode). Audit hooks cannot be removed for the life of the process.
"""
import json
import os
import sys
import time
from pathlib import Path

RESULT_NAMES = {'score.json', 'score.md', 'decision.json', 'prereg_decision.json', 'prereg_decision.md', 'SCORE_BINDING.json'}
ALLOWED_IN_TRUTH = {'TRUTH_MANIFEST.json'}
_STATE = dict(installed=False, checked=0, refused=0, subprocesses=[])


def _real(p, dir_fd=None):
    try:
        q = os.fsdecode(os.fspath(p))
        if dir_fd is not None and not os.path.isabs(q):
            q = os.path.join(os.readlink(f'/proc/self/fd/{int(dir_fd)}'), q)
        return os.path.realpath(q)
    except (TypeError, ValueError, OSError):
        return None


def forbidden(path, root, ext_runs, pred_closed):
    """Reason string if `path` (already realpath) must not be opened by a production stage, else None."""
    if not path.startswith(root + os.sep):
        return None
    parts = path.split(os.sep)
    if 'truth' in parts[:-1] and parts[-1] not in ALLOWED_IN_TRUTH:
        return 'reference (truth) file'
    if any(x.startswith('precal') for x in parts[:-1]) or 'decision' in parts[-1].lower():
        return 'calibration / decision file'
    for e in ext_runs:
        if os.path.dirname(path) == e and parts[-1] in RESULT_NAMES:
            return 'result file of an external run'
    for e in pred_closed:
        if path.startswith(e + os.sep) and 'pred' in path[len(e) + 1:].split(os.sep)[:-1]:
            return 'prediction-side file (pred/) of an external run'
    return None


def install(root, ext_runs=(), pred_closed=(), log_dir=None, stage=''):
    """Install the guard for this process. root: studies; ext_runs: every external run folder of the config;
    pred_closed: the external runs whose pred trees are closed (normally all of them)."""
    if _STATE['installed']:
        raise RuntimeError('truth guard already installed in this process')
    root = _real(root); ext = [_real(e) for e in ext_runs]; pro = [_real(e) for e in pred_closed]
    log_dir = Path(log_dir) if log_dir else None

    def refuse(p, why):
        _STATE['refused'] += 1
        if log_dir is not None:
            try:
                fd = os.open(str(log_dir / 'guard_refused.jsonl'), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                os.write(fd, (json.dumps(dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), pid=os.getpid(), stage=stage,
                                              path=p, reason=why)) + '\n').encode()); os.close(fd)
            except OSError:
                pass
        raise PermissionError(f'truth guard: a production stage ({stage}) tried to open a {why}: {p}')

    def check(path, dir_fd=None):
        p = _real(path, dir_fd)
        if p is None:
            return
        _STATE['checked'] += 1
        why = forbidden(p, root, ext, pro)
        if why:
            refuse(p, why)

    def hook(event, args):
        if event == 'open' and args and not isinstance(args[0], int):
            check(args[0])
        elif event == 'subprocess.Popen' and args:
            _STATE['subprocesses'].append([os.fsdecode(str(args[0]))] + [os.fsdecode(str(a)) for a in list(args[1] or [])[:6]])
    sys.addaudithook(hook)
    _os_open = os.open

    def guarded_os_open(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is not None:
            check(path, dir_fd)
        return _os_open(path, flags, mode, dir_fd=dir_fd)
    os.open = guarded_os_open
    if True:   # torch's file loaders that do not go through Python's open
        try:
            import torch
            for owner, name in ((torch, 'from_file'), (torch.UntypedStorage, 'from_file')):
                orig = getattr(owner, name)

                def wrapped(filename, *a, _orig=orig, **kw):
                    check(filename)
                    return _orig(filename, *a, **kw)
                setattr(owner, name, staticmethod(wrapped) if owner is torch.UntypedStorage else wrapped)
        except ImportError:
            pass
    _STATE['installed'] = True
    if log_dir is not None:
        import atexit

        def _final():
            try:
                fd = _os_open(str(log_dir / 'guard_runs.jsonl'), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                os.write(fd, (json.dumps(dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), pid=os.getpid(), stage=stage,
                                              opens_checked=_STATE['checked'], refused=_STATE['refused'],
                                              subprocesses=_STATE['subprocesses'][:50], n_subprocesses=len(_STATE['subprocesses']))) + '\n').encode()); os.close(fd)
            except OSError:
                pass
        atexit.register(_final)
    return _STATE


def state():
    return dict(_STATE)
