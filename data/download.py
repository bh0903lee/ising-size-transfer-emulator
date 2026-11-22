"""Download, check and unpack the archive records.

Usage:
    python data/download.py --record verification [--dest DIR]
    python data/download.py --record training [--dest DIR] [--only NAME ...]

Record A "verification" unpacks into DIR (default: $ISEMU_ARCHIVE or data/archive), where verify/ looks for it.
Record B "training data" unpacks the main-text training contracts into the data root of the pipelines
(default: $ISEMU_DATA or data/store).
Every tarball is checked against data/SHA256SUMS_<record> before it is unpacked.
Only the Python standard library is used.

The record DOIs are assigned at publication. Until they are entered in RECORDS below, this script prints where the
records will be announced and what to do with manually downloaded files, and exits with status 2.
"""
import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# DOI and file URL of each record: assigned at publication (None until then).
RECORDS = {
    'verification': {
        'title': 'Record A "verification" (about 1.04 GB)',
        'doi': None,
        'url': None,          # e.g. 'https://zenodo.org/records/<id>/files/{name}?download=1'
        'sums': 'SHA256SUMS_A_verification',
        'env': 'ISEMU_ARCHIVE', 'default': 'archive',
    },
    'training': {
        'title': 'Record B "training data" (about 30.5 GB)',
        'doi': None,
        'url': None,
        'sums': 'SHA256SUMS_B_training_data',
        'env': 'ISEMU_DATA', 'default': 'store',
    },
}

NOT_PUBLISHED = """\
The archive records are not linked yet: their DOIs are assigned at publication.

  {a}
  {b}

The DOIs will be given in README.md (section "Data") and in RECORDS at the top of data/download.py.
If you already have the tarballs of a record, put them in one folder and run

  sha256sum -c {sums}        (in that folder; add --ignore-missing for a partial download)
  python data/download.py --record {record} --cache <that folder>

which checks and unpacks them without downloading."""


def sums(rec):
    out = {}
    for line in (HERE / rec['sums']).read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            out[name.strip()] = h
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest):
    tmp = dest.with_suffix(dest.suffix + '.part')
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
        while True:
            block = r.read(1 << 22)
            if not block:
                break
            f.write(block)
    tmp.replace(dest)


def safe_extract(tar, dest):
    root = Path(dest).resolve()
    for m in tar.getmembers():
        target = (root / m.name).resolve()
        if root != target and root not in target.parents:
            raise RuntimeError(f'unsafe path in archive: {m.name}')
        if m.issym() or m.islnk():
            raise RuntimeError(f'links are not allowed in archive: {m.name}')
    tar.extractall(root)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--record', required=True, choices=sorted(RECORDS))
    ap.add_argument('--dest', help='target directory (default depends on the record, see above)')
    ap.add_argument('--cache', default=str(HERE / 'cache'), help='folder that holds (or receives) the tarballs')
    ap.add_argument('--only', nargs='*', help='tarball names to use (default: all of the record)')
    a = ap.parse_args()
    rec = RECORDS[a.record]
    wanted = sums(rec)
    if a.only:
        wanted = {n: h for n, h in wanted.items() if n in a.only}
    if not wanted:
        sys.exit('no tarball of this record matches --only')
    cache = Path(a.cache)
    dest = Path(a.dest or os.environ.get(rec['env'], str(HERE / rec['default'])))
    present = {n for n in wanted if (cache / n).exists()}
    if rec['url'] is None and present != set(wanted):
        print(NOT_PUBLISHED.format(a=RECORDS['verification']['title'], b=RECORDS['training']['title'],
                                   sums=HERE / rec['sums'], record=a.record))
        if present:
            print(f'\nMissing in {cache}: ' + ', '.join(sorted(set(wanted) - present)))
        return 2
    cache.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    for name, h in sorted(wanted.items()):
        local = cache / name
        if not local.exists() or (rec['url'] is not None and sha256(local) != h):
            print('downloading', name, flush=True)
            fetch(rec['url'].format(name=name), local)
        got = sha256(local)
        if got != h:
            sys.exit(f'checksum mismatch for {name}: {got} != {h}')
        print('unpacking', name, flush=True)
        with tarfile.open(local) as t:
            safe_extract(t, dest)
    print('done:', dest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
