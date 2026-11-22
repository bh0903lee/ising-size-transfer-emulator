"""Level 2 integrity checks: prediction locks, reference manifests, extracts and archived originals.

records/<run>/LOCK.json and records/<run>/truth/TRUTH_MANIFEST.json are the byte-identical lock records (they contain
build-machine paths; see records/README.md). For each locked run:
  - sha256(LOCK.json) is the lock digest stored in the released score file and in the reference manifest (lock_sha);
  - sha256(TRUTH_MANIFEST.json) is the manifest digest stored in the score file;
  - every extract declares source hashes that a lock (predictions) or manifest (files) lists;
  - every original locked file in record A (records/originals/<run>/...) has the hash the lock lists.
Code hashes in the locks refer to the unreleased internal code and are not checked.
"""
import json

from verify.common import archive_path, archive_root, records_root, results_root, sha256_file

_RUNS = None


def lock_runs():
    """{run: dict(lock=path, manifest=path or None)} for every LOCK.json under records/."""
    global _RUNS
    if _RUNS is None:
        _RUNS = {}
        root = records_root()
        if root.exists():
            for p in sorted(root.rglob('LOCK.json')):
                run = str(p.parent.relative_to(root))
                m = p.parent / 'truth' / 'TRUTH_MANIFEST.json'
                _RUNS[run] = dict(lock=p, manifest=m if m.exists() else None)
    return _RUNS


def _find(obj, key):
    """All string values of a key anywhere in a JSON object."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, str):
                out.append(v)
            out += _find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            out += _find(v, key)
    return out


def declared(run, rel, h):
    """True if a lock record of `run` declares `rel` with sha256 `h` (lock predictions or manifest files)."""
    r = lock_runs().get(run)
    if not r:
        return False
    lk = json.loads(r['lock'].read_text())
    if lk.get('predictions', {}).get(rel) == h or lk.get('files', {}).get(rel) == h:
        return True
    if r['manifest'] is not None:
        return json.loads(r['manifest'].read_text()).get('files', {}).get(rel) == h
    return False


def check_run(run, r, out):
    ok = True
    lsha = sha256_file(r['lock'])
    scores = sorted((results_root() / run).glob('score*.json'))
    if not scores:
        out(f'  {run}: no released score file'); return False
    docs = [json.loads(s.read_text()) for s in scores]
    if not any(lsha in _find(d, 'lock_sha256') for d in docs):
        out(f'  {run}: lock digest {lsha[:12]} not found in the score file'); ok = False
    if r['manifest'] is not None:
        man = json.loads(r['manifest'].read_text())
        if man.get('lock_sha') != lsha:
            out(f'  {run}: reference manifest is bound to another lock'); ok = False
        msha = sha256_file(r['manifest'])
        ms = {x for d in docs for x in _find(d, 'manifest_sha256') + _find(d, 'truth_manifest_sha256')}
        if ms and msha not in ms:
            out(f'  {run}: manifest digest not found in the score file'); ok = False
    orig = archive_path('records') / 'originals' / run
    n = 0
    if orig.exists():
        lk = json.loads(r['lock'].read_text())
        for rel, h in {**lk.get('files', {}), **lk.get('predictions', {})}.items():
            p = orig / rel
            if p.exists():
                n += 1
                if sha256_file(p) != h:
                    out(f'  {run}: archived original {rel} does not match the lock'); ok = False
    out(f'  {run}: lock {lsha[:12]} {"bound to the score file" if ok else "PROBLEM"}'
        f'{f", {n} archived originals match the lock" if n else ""}')
    return ok


def check_extracts(out):
    """Every extract file of a locked run: its lock digest equals the run's lock record, and each declared source hash
    is listed in a lock record (predictions) or reference manifest (files). Extracts of runs without a prediction lock
    (factorial, family) are counted only."""
    import numpy as np
    from verify.extracts import roots
    runs = lock_runs(); ok = True; n = nlock = 0
    for root in roots(2):
        for f in sorted(root.rglob('*.npz')):
            if f.name.endswith('.tmp.npz'):
                continue
            with np.load(f, allow_pickle=False) as z:
                if 'source_sha256' not in z.files or 'source_run' not in z.files:
                    continue
                run = str(z['source_run']); kind = str(z['kind']) if 'kind' in z.files else ''
                pairs = list(zip(np.atleast_1d(z['source_files']).tolist(), np.atleast_1d(z['source_sha256']).tolist()))
                lsha = str(z['lock_sha']) if 'lock_sha' in z.files else ''
                sch = str(z['schema']) if 'schema' in z.files else ''
            n += 1
            if run not in runs or sch.endswith('rng_v1') or 'rng' in sch:
                continue
            nlock += 1
            if kind in ('truth', 'pilot'):
                good = all(any(declared(r, rel, h) for r in runs) for rel, h in pairs)
            else:
                good = all(declared(run, rel, h) for rel, h in pairs)
                if lsha and lsha != sha256_file(runs[run]['lock']):
                    out(f'  extract {f.relative_to(root)}: lock_sha differs from the lock record'); ok = False
            if not good:
                out(f'  extract {f.relative_to(root)}: declared source hash not in the lock records'); ok = False
    out(f'  extracts: {n} files, {nlock} of locked runs checked against the lock records')
    return ok and n > 0


def check_freeze(out):
    """records/freeze_extract/*.json: the freeze-manifest original, the registration documents and the original
    configuration files archived in record A must have the sha256 stated in the extract (code hashes refer to unreleased
    internal code and are not checked)."""
    fx = records_root() / 'freeze_extract'
    if not fx.exists():
        out('  freeze extracts: none found'); return False
    A = archive_path('freeze').parent; ok = True; n = 0

    def chk(rel, h, what):
        nonlocal ok, n
        p = A / rel
        n += 1
        if not p.exists():
            out(f'  {what}: {rel} missing in record A'); ok = False
        elif sha256_file(p) != h:
            out(f'  {what}: {rel} does not match the stated sha256'); ok = False
    for p in sorted(fx.glob('*.json')):
        d = json.loads(p.read_text())
        if d.get('original_manifest'):
            chk(d['original_manifest'], d['original_manifest_sha256'], p.stem)
        for e in d.get('registration_sha256', []) + [dict(public_path=x['archive_path'], sha256=x['sha256'])
                                                       for x in d.get('registration_documents_archived', [])]:
            chk(e['public_path'], e['sha256'], p.stem)
        for e in d.get('config_sha256', []):
            if e['public_path'].startswith('records/originals/'):
                chk(e['public_path'], e['sha256'], p.stem)
    out(f'  freeze manifests, study plans and original configurations: {n} hashes checked')
    return ok


def check_all(out):
    out('level 2 integrity:')
    runs = lock_runs()
    if not runs:
        out('  no lock records found under records/'); return False
    ok = all([check_run(run, r, out) for run, r in runs.items()])
    ok &= check_extracts(out)
    ok &= check_freeze(out)
    return ok
