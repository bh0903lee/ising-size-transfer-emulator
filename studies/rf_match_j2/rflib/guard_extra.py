"""Second reference guard for the production stages of rf_match_j2 (in addition to G1's bjplib.truthguard, unchanged).

G1's truthguard closes the reference (truth) files, the result files named score.json / score.md / decision files and
pred/ of the EXTERNAL runs (contract run C_OUT/s<k>, protocol run I9_OUT_s<k>). This study has two more kinds of
result-bearing files a production stage never needs:
  (a) every file under any folder named OUT* at any depth of studies/backbone_j2_potts (OUT_j2_s<k>: the radius-7
      MPNN units this study is compared with; SCRATCH_cudacheck/OUT_j2 etc.), and every G1 file whose name starts with
      'SUMMARY', 'score' or 'phase_metrics' (except code files *.py / *.pyc) (Audit C4b);
  (b) result files of this study's own outputs: any file under rf_match_j2/OUT_* whose name starts with 'score',
      'rf_post', 'phase_metrics' or 'SUMMARY', and rf_match_j2/SUMMARY* (a P = 400 stage cannot read the P = 200 scores).
install() adds a Python audit hook (sys.addaudithook) on the 'open' event (builtins / io.open and os.open raise it) that
raises PermissionError for those paths (realpath) and appends the refusal to <log_dir>/guard_extra_refused.jsonl.
Scope as G1's guard: Python-level opens only (no C-level IO, no child processes). Hooks cannot be removed.
"""
import json
import os
import sys
import time
from pathlib import Path

PREFIXES = ('score', 'rf_post', 'phase_metrics', 'SUMMARY')
_STATE = dict(installed=False, refused=0)

G1_RESULT = ('SUMMARY', 'score', 'phase_metrics')   # file names (code files *.py excepted: G1's phase_metrics.py is code)


def forbidden(path, here, g1):
    """Reason if `path` (realpath) must not be opened by a production stage of this study, else None."""
    if path.startswith(g1 + os.sep):
        rest = path[len(g1) + 1:].split(os.sep)   # Audit C4b: any OUT* folder at any depth (e.g. SCRATCH_cudacheck/OUT_j2)
        if any(x.startswith('OUT') for x in rest[:-1]) or (rest[-1].startswith(G1_RESULT) and not rest[-1].endswith(('.py', '.pyc'))):
            return 'G1 output / result file (radius-7 reference units)'
    if path.startswith(here + os.sep):
        rest = path[len(here) + 1:].split(os.sep)
        if (rest[0].startswith('OUT') and rest[-1].startswith(PREFIXES)) or (len(rest) == 1 and rest[0].startswith('SUMMARY')):
            return 'result file of this study'
    return None


def install(here, g1, log_dir, stage):
    if _STATE['installed']:
        return
    here, g1 = os.path.realpath(here), os.path.realpath(g1); log = Path(log_dir) / 'guard_extra_refused.jsonl'

    def hook(event, args):
        if event != 'open' or not args or isinstance(args[0], int):
            return
        try:
            p = os.path.realpath(os.fsdecode(args[0]))
        except (TypeError, ValueError):
            return
        why = forbidden(p, here, g1)
        if why:
            _STATE['refused'] += 1
            try:
                with open(log, 'a') as f:   # our own log (not forbidden)
                    f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), stage=stage, path=p, why=why)) + '\n')
            except OSError:
                pass
            raise PermissionError(f'rf_match_j2 guard: {why}: {p}')
    sys.addaudithook(hook); _STATE['installed'] = True


def state():
    return dict(_STATE)
