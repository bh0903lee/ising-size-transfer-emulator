"""Shared integrity checks for the group-recorded spatial studies (E7 failed_spatial, N14b spatial_groups).

Not a number source (not in SOURCES); imported by e7_failed_spatial.py and n14b_spatial_groups.py. Reads only.

Both studies ran on the A5000 pool (copy of the repository at /home/user/p3a5k) and their OUT and post-processing
folders were returned to the NAS with a RETURN_MANIFEST (sha256 per file). Their LOCK.json stores the code and config
files with absolute pool paths, so sgr_post.verify_lock on the NAS reports every code file as changed (the path does not
exist here). check_lock() maps the pool prefix to the NAS repository root and compares the content hashes instead.
"""
import hashlib
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
POOL = '/home/user/p3a5k/'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rd(rel):
    return json.loads((ROOT / rel).read_text())


def pinned(pins):
    """every pinned input file still has its sha256"""
    for rel, h in pins.items():
        assert sha(ROOT / rel) == h, f'pinned input changed: {rel}'


def nas(p):
    assert p.startswith(POOL), p
    return ROOT / p[len(POOL):]


def check_return(dirrel, rehash=True):
    """RETURN_MANIFEST of a returned folder: verified, no failures, and (rehash) every listed file has its sha256 now."""
    M = rd(f'{dirrel}/RETURN_MANIFEST.json')
    assert M['verified'] is True and not M['failures'] and M['root'] == POOL.rstrip('/'), dirrel
    assert M['n_files'] == len(M['files'])
    if rehash:
        for f, h in M['files'].items():
            assert sha(ROOT / dirrel / f) == h, f'{dirrel}/{f}'
    return M['files']


def check_lock(outrel):
    """LOCK.json of an OUT returned from the pool.
    - code and config entries: absolute pool paths; mapped to the NAS root, every file exists with the locked sha256;
    - predictions and truth files: equal to the hashes in OUT/RETURN_MANIFEST.json (written on the pool at return and
      verified at the destination), so the returned npz are the locked ones (not re-hashed here: size);
    - score.json carries the lock and truth-manifest checks of the scorer (ok) with the same digests.
    Returns (n code+config files, n predictions, n truth files, lock sha256)."""
    L = rd(f'{outrel}/LOCK.json')
    lsha = sha(ROOT / outrel / 'LOCK.json')
    n = 0
    for sec in ('code', 'config'):
        for p, h in L[sec].items():
            q = nas(p)
            assert q.exists() and sha(q) == h, f'locked file differs on the NAS: {p}'
            n += 1
    files = check_return(outrel, rehash=False)
    for k in ('score.json', 'LOCK.json', 'truth/TRUTH_MANIFEST.json', 'cfg_effective.json'):
        assert sha(ROOT / outrel / k) == files[k], k
    assert all(files.get(k) == h for k, h in L['predictions'].items())
    T = rd(f'{outrel}/truth/TRUTH_MANIFEST.json')
    assert T['lock_sha'] == lsha and all(files.get(k) == h for k, h in T['files'].items())
    S = rd(f'{outrel}/score.json')
    assert S['lock']['ok'] is True and S['lock']['lock_sha256'] == lsha
    assert not S['lock']['code_changed'] and not S['lock']['config_changed'] and not S['lock']['changed_predictions']
    assert S['truth_manifest']['ok'] is True and S['truth_manifest']['lock_match'] is True
    assert S['truth_manifest']['manifest_sha256'] == sha(ROOT / outrel / 'truth/TRUTH_MANIFEST.json')
    return n, len(L['predictions']), len(T['files']), lsha
