"""Gated, provenance-recording run of the frozen G1 phase post-processing (Audit full-followups audit 2026-12-01, m01).

  python -B phase_metrics_gated.py --kind j2|potts --cfg CFG --out OUT [--nboot N] [--result-dir DIR]

Same arguments and the same computation as phase_metrics.py (its bases() and compute() are called unchanged; that file
is not edited). Before anything is computed:
  1. every file of ANALYSIS_MANIFEST.json (freeze_analysis.py) is compared with its sha256, and the modules this process has
     actually loaded from studies/ are compared with the list (public release: an edited or unlisted analysis file is
     reported as a warning, not refused);
  2. per base: the score file must be bound to the inputs being read - score.our_lock.lock_sha256 == sha256(base/LOCK.json),
     score.external_lock.sha == sha256(ext/LOCK.json), score.external_truth_manifest.manifest_sha256 ==
     sha256(ext/truth/TRUTH_MANIFEST.json) - otherwise refusal.
The inputs are hashed again after compute(); any change -> refusal. The result is a NEW versioned file
  <base>/phase_metrics_v2.json            (or DIR/<base relative to OUT>/phase_metrics_v2.json with --result-dir)
= {'schema': 'g1_phase_metrics_v2_gated', 'provenance': {...}, 'result': <the unchanged phase_metrics.compute() record>}.
It never overwrites an existing result (an older version stays as it is); phase_metrics.json is not written by this path.
The names E_m2_phase and E_m2_full_record inside 'result' are those of phase_metrics.py (not renamed or merged).
provenance: analysis manifest sha256 and every per-file sha256, phase_metrics.py sha256, score file + sha256, our LOCK
sha256, external LOCK sha256 + verify ok, truth manifest sha256 + verify ok, sha256 of every truth file read, cfg sha256,
argv, UTC, python / numpy versions.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
REPO = NEXT.parent
MANIFEST = HERE / 'ANALYSIS_MANIFEST.json'
SCHEMA = 'g1_phase_metrics_v2_gated'
RESULT_NAME = 'phase_metrics_v2.json'


class Refused(SystemExit):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return os.path.relpath(os.path.realpath(p), REPO)


def _warn(msg):
    """Public release: code hashes are reported, not enforced (data bindings below still refuse)."""
    print(f'warning: {msg} (not enforced)', file=sys.stderr, flush=True); warnings.warn(msg)


def gate_code():
    """Step 1 (before importing the analysis): the manifest files are compared (warning on a mismatch). Returns (manifest
    sha256 or None, files)."""
    if not MANIFEST.exists():
        _warn(f'{MANIFEST} missing (run freeze_analysis.py)'); return None, {}
    m = json.loads(MANIFEST.read_text())
    if m.get('schema') != 'g1_analysis_manifest_v1':
        _warn(f'unexpected manifest schema {m.get("schema")!r}')
    files = m.get('files') or {}
    for need in ('studies/backbone_j2_potts/phase_metrics.py', rel(__file__)):
        if need not in files:
            _warn(f'{need} not in {MANIFEST.name}')
    bad = [f for f, h in files.items() if not (REPO / f).is_file() or sha(REPO / f) != h]
    if bad:
        _warn(f'analysis code differs from {MANIFEST.name}: {bad}')
    return sha(MANIFEST), files


def gate_loaded(files):
    """Step 1b (after importing): module files of studies/ outside the manifest loaded by this process (warning)."""
    nxt = os.path.realpath(NEXT); extra = []
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None)
        if f and os.path.isabs(f):
            r = os.path.realpath(f)
            if r.startswith(nxt + os.sep) and os.path.isfile(r) and rel(r) not in files:
                extra.append(rel(r))
    if extra:
        _warn(f'loaded analysis files not in {MANIFEST.name}: {sorted(set(extra))}')


def _redirected(base, target):
    """base as a Path whose ONLY change is that base / 'phase_metrics.json' -> target (compute() writes there)."""
    class _P(type(Path())):
        def __truediv__(self, k):
            return Path(target) if k == 'phase_metrics.json' else Path(str(self)) / k
    return _P(str(base))


def input_hashes(base, ext):
    base, ext = Path(str(base)).resolve(), Path(str(ext)).resolve()
    sp = base / ('score_i9.json' if (base / 'score_i9.json').exists() else 'score.json')   # same choice as compute()
    tm = ext / 'truth' / 'TRUTH_MANIFEST.json'
    return dict(score_file=str(sp), score_sha256=sha(sp), our_lock_sha256=sha(base / 'LOCK.json'),
                external_run=str(ext), external_lock_sha256=sha(ext / 'LOCK.json'),
                truth_manifest_sha256=sha(tm) if tm.exists() else None)


def gate_binding(h):
    """Step 2: the score file is the score of exactly these locks and this truth manifest."""
    sc = json.loads(Path(h['score_file']).read_text()); bad = []
    if (sc.get('our_lock') or {}).get('lock_sha256') != h['our_lock_sha256']:
        bad.append('score.our_lock.lock_sha256 != sha256(our LOCK.json)')
    if (sc.get('external_lock') or {}).get('sha') != h['external_lock_sha256']:
        bad.append('score.external_lock.sha != sha256(external LOCK.json)')
    if (sc.get('external_truth_manifest') or {}).get('manifest_sha256') != h['truth_manifest_sha256']:
        bad.append('score.external_truth_manifest.manifest_sha256 != sha256(truth/TRUTH_MANIFEST.json)')
    if bad:
        raise Refused(f'refused: {h["score_file"]}: ' + '; '.join(bad))


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kind', required=True, choices=['j2', 'potts']); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--nboot', type=int); ap.add_argument('--result-dir')
    a = ap.parse_args(argv)
    msha, files = gate_code()
    sys.path.insert(0, str(HERE))
    import phase_metrics as PMx
    import j2_mlb  # noqa: F401  (imported lazily by phase_metrics.bases(); loaded here so the closure gate sees it)
    import pbb  # noqa: F401
    if rel(PMx.__file__) != 'studies/backbone_j2_potts/phase_metrics.py':
        raise Refused(f'refused: imported phase_metrics from {PMx.__file__}')
    gate_loaded(files)
    from h2hlib import lock
    bs = PMx.bases(a.kind, a.cfg, a.out)
    if not bs:
        raise Refused('no locked output found')
    plan = []
    for base, cfg, ext, units in bs:
        dest = (Path(a.result_dir) / os.path.relpath(base, a.out) if a.result_dir else Path(base)) / RESULT_NAME
        if dest.exists():
            raise Refused(f'refused: {dest} exists (results are not overwritten; use another --result-dir)')
        h = input_hashes(base, ext); gate_binding(h); plan.append((base, cfg, ext, units, dest, h))
    written = []
    for base, cfg, ext, units, dest, h in plan:
        nb = a.nboot or int(cfg.get('nboot_i9', cfg.get('nboot', 1000)))
        allow = bool(cfg.get('smoke_allow_external_integrity_failure') or cfg.get('allow_external_integrity_failure'))
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix='.pm_inner_', dir=str(dest.parent)); os.close(fd)
        try:
            res = PMx.compute(_redirected(base, tmp), cfg, ext, units, nb, allow)
        finally:
            os.unlink(tmp)
        if input_hashes(base, ext) != h:
            raise Refused(f'refused: inputs of {base} changed during the computation')
        if res.get('score_sha256') != h['score_sha256'] or res.get('our_lock_sha256') != h['our_lock_sha256']:
            raise Refused(f'refused: compute() read a different score / LOCK than the gate hashed ({base})')
        ve = lock.verify(Path(ext) / 'LOCK.json', ext); tm = lock.verify_truth_manifest(ext, ve['lock_sha256'])
        truth = {k: sha(Path(ext) / 'truth' / f'truth_{k}.npz') for k in res['protocols']}
        prov = dict(analysis_manifest=rel(MANIFEST), analysis_manifest_sha256=msha, analysis_files=files,
                    phase_metrics_sha256=sha(HERE / 'phase_metrics.py'),
                    gate_sha256=sha(__file__), **h, external_lock_ok=bool(ve['ok']), truth_manifest_ok=bool(tm['ok']),
                    allow_external_integrity_failure=allow, truth_files_sha256=truth,
                    cfg=str(Path(a.cfg).resolve()), cfg_sha256=sha(a.cfg), base=str(Path(str(base)).resolve()), nboot=nb, argv=list(argv if argv is not None else sys.argv[1:]),
                    utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), python=platform.python_version(),
                    numpy=sys.modules['numpy'].__version__)
        rec = dict(schema=SCHEMA, provenance=prov, result=res)
        fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        os.write(fd, json.dumps(rec, indent=1, default=float).encode()); os.close(fd)
        written.append(str(dest)); print('wrote', dest, flush=True)
    return written


def main(argv=None):
    run(argv); return 0


if __name__ == '__main__':
    sys.exit(main())
