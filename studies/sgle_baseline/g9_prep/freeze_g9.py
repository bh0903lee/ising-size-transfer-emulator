"""Write studies/sgle_baseline/FREEZE_MANIFEST_g9.json = the files of FREEZE_MANIFEST.json (unchanged, same sha256)
+ the nodeD launcher run_n17_g9.sh (nodeD prep 2026-12-07; same method as studies/a5k_prep/freeze_a5k.py). The
study's `n17.py freezelist` cannot add a launcher outside its freeze list, so this small script writes the json. A frozen
file whose sha256 changed gives a warning (code / config hashes are not enforced in the released code); it never
overwrites an existing manifest.
   python3 freeze_g9.py <repo root>"""
import hashlib, json, sys, time
from pathlib import Path

root = Path(sys.argv[1]).resolve(); d = root / 'studies' / 'sgle_baseline'
base = d / 'FREEZE_MANIFEST.json'; dst = d / 'FREEZE_MANIFEST_g9.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if dst.exists():
    raise SystemExit(f'{dst} exists; refusing to overwrite')
m = json.loads(base.read_text()); files = dict(m['files'])
if m.get('pending'):
    raise SystemExit(f'FREEZE_MANIFEST.json has pending entries {m["pending"]}')
bad = [x for x, h in files.items() if not (root / x).is_file() or sha(root / x) != h]
if bad:
    print(f'WARNING files differ from FREEZE_MANIFEST.json: {bad}')
lk = 'studies/sgle_baseline/run_n17_g9.sh'
assert lk not in files
files[lk] = sha(root / lk)
out = dict(study=m['study'] + ' (nodeD GPUs 4-7)', frozen_utc=time.strftime('%F %T', time.gmtime()),
           base_manifest=dict(path='studies/sgle_baseline/FREEZE_MANIFEST.json', sha256=sha(base), created_utc=m['created_utc'], n_files=len(m['files'])),
           added=[lk], note='nodeD prep 2026-12-07: the frozen file list of FREEZE_MANIFEST.json unchanged (same sha256) + the nodeD launcher; '
                            'written by studies/sgle_baseline/g9_prep/freeze_g9.py (n17.py freezelist cannot add a launcher outside its freeze list)',
           pending=[], files=dict(sorted(files.items())))
dst.write_text(json.dumps(out, indent=1) + '\n'); print(f'{dst}: {len(files)} files ({len(m["files"])} frozen + 1 launcher)')
