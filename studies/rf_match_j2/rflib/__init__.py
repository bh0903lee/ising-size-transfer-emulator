"""rf_match_j2: receptive-radius study on the J2 = 0.5 contracts (PLAN.md).

Everything numerical is REUSED by read-only import; no file outside this folder is modified:
  studies/ml_baselines   mlb.py (stages select / build / i9roll / lock / score), mlblib (MPNNKernel, factory, engines)
  studies/backbone_j2_potts  j2_mlb.py (guard, config checks, GPU fault and divergence rules), bjplib.{truthguard, jq,
                                 divergence}, phase_metrics.py (E_m2_phase)
  studies/headtohead     h2hlib.kernels.FieldEmu (emulator wrapper), select / train / rollout_val code, lock, score
  studies/factorial      fmodel.FEmu (the N13 emulator structures; imported by path like drive_structure/dstr.py)
  studies/protocol       proto (schedules, errors, cycles report, phase curves)

register() is the ONE runtime extension of the frozen mlb, applied in every process of this study before mlb computes any
identity (rf_mlb.py, rq.py, rf_post.py, tests):
  1. mlblib.models.FAMILIES['femu'] = rflib.femu.FEmuKernel (a new key in the factory table; nothing else changes);
  2. the files that define a femu number (rflib/__init__.py, rflib/femu.py, factorial/fmodel.py) are appended to
     mlb.TRAIN_CODE and mlb.ROLL_CODE, so every candidate / net / rollout identity binds their bytes (MPNN units too:
     one code identity for the whole study);
  3. this study's entry and reused wrapper files are appended to mlb.OUR_CODE, so the lock records and verifies them.
No frozen file is edited; the lists are mutated in memory of the current process only.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NEXT = HERE.parent
REPO = NEXT.parent
G1 = NEXT / 'backbone_j2_potts'
FMODEL_PY = NEXT / 'factorial' / 'fmodel.py'
LIB = HERE / 'rflib'
MODEL_CODE = [LIB / '__init__.py', LIB / 'femu.py', FMODEL_PY]
LOCK_CODE = MODEL_CODE + [LIB / 'guard_extra.py', HERE / 'rf_mlb.py', G1 / 'j2_mlb.py', G1 / 'bjplib' / 'truthguard.py', G1 / 'bjplib' / 'divergence.py']
if str(G1) not in sys.path:
    sys.path.insert(1, str(G1))
import bjplib  # noqa: E402  (G1 package: paths, truthguard, jq)

_DONE = dict(registered=False)


def register():
    """Apply the runtime extension (module docstring). Idempotent; returns the mlb module."""
    bjplib.use_mlb()
    from mlblib import models
    from . import femu
    cur = models.FAMILIES.get('femu')
    if cur is not None and cur is not femu.FEmuKernel:
        raise RuntimeError('mlblib.models.FAMILIES["femu"] is already taken by another class')
    models.FAMILIES['femu'] = femu.FEmuKernel
    import mlb
    for lst, add in ((mlb.TRAIN_CODE, MODEL_CODE), (mlb.ROLL_CODE, MODEL_CODE), (mlb.OUR_CODE, LOCK_CODE)):
        have = {Path(x).resolve() for x in lst}
        for f in add:
            if Path(f).resolve() not in have:
                lst.append(Path(f))
    _DONE['registered'] = True
    return mlb


def registered():
    return _DONE['registered']


def rel(p):
    return os.path.relpath(Path(p).resolve(), REPO)
