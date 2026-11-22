"""Check the lock records against ALLOWLIST.tsv.

The lock files in this folder are released byte-identical, so they still contain paths of the machine on which the
studies ran, old folder names and a few internal study codes. ALLOWLIST.tsv lists every such span (file, byte offset,
length, kind, sha256 of the span) and, for the three text locks, the sha256 of the whole file.

This script checks that
  1. every listed span is present at its offset (sha256 of the span bytes), and every whole-file hash matches;
  2. outside the listed spans (and in files without any listed span) the files contain no absolute path, no old
     folder name and no study code.
The names searched for in step 2 are read from the listed spans themselves, so none is written in this script.

    python records/check_allowlist.py
"""
import hashlib
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = {'README.md', 'ALLOWLIST.tsv', 'check_allowlist.py'}
ABS_PATH = re.compile(rb'(?<![\w.:/-])/[A-Za-z0-9_]+/[A-Za-z0-9_.-]+')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def lock_files():
    for dp, dn, fn in os.walk(HERE):
        dn.sort()
        for f in sorted(fn):
            rel = Path(dp, f).relative_to(HERE).as_posix()
            if rel not in SKIP and not rel.startswith('freeze_extract/'):
                yield rel


def main():
    allow = {}
    for line in (HERE / 'ALLOWLIST.tsv').read_text().splitlines():
        if line and not line.startswith('#'):
            f, off, n, kind, h = line.split('\t')
            allow.setdefault(f, []).append((int(off), int(n), kind, h))
    bad = []
    data = {f: (HERE / f).read_bytes() for f in lock_files()}
    for f in sorted(set(allow) - set(data)):
        bad.append(f'{f}: listed but not present')
    names, codes, roots = set(), set(), []
    blanked = {}
    for f, b in data.items():
        spans = allow.get(f, [])
        if spans and spans[0][2] == 'whole_file':
            if len(spans) != 1 or spans[0][3] != sha(b):
                bad.append(f'{f}: whole-file sha256 differs')
            continue
        rest = bytearray(b)
        for off, n, kind, h in spans:
            span = b[off:off + n]
            if sha(span) != h:
                bad.append(f'{f}: span at {off} (+{n}) differs')
                continue
            rest[off:off + n] = b' ' * n
            if kind == 'abs_path':
                roots.append(span)
            elif kind == 'rel_path':
                names.add(span.split(b'/')[0] + b'/')
            else:
                codes.add(span.strip(b'"'))
        blanked[f] = bytes(rest)
    if roots:
        root = os.path.commonprefix(roots)
        root = root[:root.rfind(b'/') + 1]
        names |= {r[len(root):].split(b'/')[0] + b'/' for r in roots if b'/' in r[len(root):]}
    tokens = [re.compile(re.escape(n)) for n in sorted(names)] + [re.compile(rb'\b' + re.escape(c) + rb'\b') for c in sorted(codes)]
    for f, rest in blanked.items():
        for rx in [ABS_PATH] + tokens:
            m = rx.search(rest)
            if m:
                bad.append(f'{f}: unlisted span at byte {m.start()} (length {m.end() - m.start()})')
    for x in bad:
        print('FAIL', x)
    n_spans = sum(len(v) for v in allow.values())
    print(f'{len(data)} lock files, {n_spans} listed spans:', 'OK' if not bad else f'{len(bad)} problem(s)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
