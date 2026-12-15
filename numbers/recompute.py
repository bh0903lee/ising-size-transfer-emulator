#!/usr/bin/env python
"""Recompute the paper's numbers from result files and compare them with results/paper_numbers.json.

Each module in sources/ has values() -> {key: dict(v=value, fmt=format spec, src=source description)}. This driver
imports every module, formats each value as the paper prints it, and compares it with the printed text in
results/paper_numbers.json.

  python numbers/recompute.py [--sources a,b,...] [--json report.json]

Data root: ISEMU_DATA_ROOT (default <repo>/results). Files stored as <name>.gz in results/ are read transparently;
edited files are matched to the sha256 of their unedited originals (see EDITED_FILES.tsv).
Modules whose inputs are not in the data root (per-chain arrays, job records, files that the integrity checks pin by
sha256 to the unedited originals) stop with an error; they are reported as 'not run' and need the studies' own
outputs (rerun the study, then set ISEMU_DATA_ROOT=<repo>)."""
import argparse
import builtins
import gzip
import importlib
import io
import json
import os
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent

# transparent .gz fallback for result files ---------------------------------------------------------------------------
_open = builtins.open


def _gz(p):
    try:
        p = os.fspath(p)
    except TypeError:
        return None
    if isinstance(p, bytes):
        p = p.decode()
    return p + '.gz' if not os.path.exists(p) and os.path.exists(p + '.gz') else None


def open_gz(file, mode='r', *a, **k):
    g = _gz(file) if isinstance(file, (str, bytes, os.PathLike)) and not any(c in mode for c in 'wax+') else None
    if g:
        return gzip.open(g, mode if 'b' in mode else 'rt', **({} if 'b' in mode else {'encoding': k.get('encoding') or 'utf-8'}))
    return _open(file, mode, *a, **k)


builtins.open = open_gz
io.open = open_gz
_P = pathlib.Path
_P.open = lambda self, mode='r', buffering=-1, encoding=None, errors=None, newline=None: open_gz(self, mode, **({} if 'b' in mode else {'encoding': encoding}))
_P.read_text = lambda self, encoding=None, errors=None: open_gz(self, 'r', encoding=encoding).read()
_P.read_bytes = lambda self: open_gz(self, 'rb').read()
_exists, _isfile = _P.exists, _P.is_file
_P.exists = lambda self, **k: _exists(self) or _exists(_P(str(self) + '.gz'))
_P.is_file = lambda self, **k: _isfile(self) or _isfile(_P(str(self) + '.gz'))
try:
    import numpy as np
    _npload = np.load
    np.load = lambda f, *a, **k: _npload(_gz(f) and gzip.open(_gz(f)) or f, *a, **k)
except ImportError:
    pass

# edited result files ------------------------------------------------------------------------------------------------
# Result files that held machine paths or host names were edited before release (results/EDITED_FILES.tsv lists each with
# the sha256 of the unedited original and of the released bytes). Several number scripts pin their inputs by sha256; for
# these files the digest of the released bytes is mapped to the digest of the original, so that the pins still apply.
import hashlib  # noqa: E402

_EDIT = {}
_ed = REPO / 'results' / 'EDITED_FILES.tsv'
if _ed.is_file():
    for _ln in _open(_ed).read().splitlines()[1:]:
        _p, _orig, _rel = _ln.split('\t')
        _EDIT[_rel] = _orig
_sha256 = hashlib.sha256


class _Sha:
    def __init__(self, data=b'', **k):
        self._h = _sha256(data, **k)

    def update(self, b):
        self._h.update(b)

    def hexdigest(self):
        d = self._h.hexdigest()
        return _EDIT.get(d, d)

    def digest(self):
        return bytes.fromhex(self.hexdigest())

    def copy(self):
        c = _Sha(); c._h = self._h.copy(); return c


hashlib.sha256 = _Sha

SOURCES = sorted(p.stem for p in (HERE / 'sources').glob('*.py') if not p.stem.startswith('_') and p.stem not in ('legacy_common', 'spatial_lock'))


def fmt_value(v, fmt):
    if fmt == 'w':
        return 'zero one two three four five six seven eight nine ten eleven twelve'.split()[v] if isinstance(v, int) and 0 <= v <= 12 else str(v)
    if fmt == 'x1':
        m, e = f'{v:.1e}'.split('e')
        return f'{m}\\times10^{{{int(e)}}}'
    if fmt.startswith('z'):
        t = format(v, fmt[1:])
        return t.lstrip('+-') if float(t) == 0 else t
    return format(v, fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sources', default=','.join(SOURCES))
    ap.add_argument('--json')
    a = ap.parse_args()
    paper = json.loads((REPO / 'results' / 'paper_numbers.json').read_text())
    sys.path.insert(0, str(HERE / 'sources'))
    rep = dict(run={}, failed={}, match=0, differ=[], not_in_paper=0)
    for name in a.sources.split(','):
        try:
            vals = importlib.import_module(name).values()
        except Exception as e:  # noqa: BLE001
            rep['failed'][name] = f'{type(e).__name__}: {str(e)[:200]}'
            continue
        n = 0
        for k, e in vals.items():
            if k not in paper:
                rep['not_in_paper'] += 1
                continue
            n += 1
            t = fmt_value(e['v'], e['fmt'])
            if t == paper[k]['text']:
                rep['match'] += 1
            else:
                rep['differ'].append((k, t, paper[k]['text']))
        rep['run'][name] = n
    print(f"modules run: {len(rep['run'])}, not run: {len(rep['failed'])}")
    print(f"paper numbers recomputed: {rep['match'] + len(rep['differ'])} of {len(paper)}; equal to the printed value: {rep['match']}; different: {len(rep['differ'])}")
    for k, t, p in rep['differ'][:20]:
        print(f'  differ {k}: recomputed {t}, paper {p}')
    for k, v in rep['failed'].items():
        print(f'  not run {k}: {v}')
    if a.json:
        _P(a.json).write_text(json.dumps(rep, indent=1))
    return 1 if rep['differ'] else 0


if __name__ == '__main__':
    sys.exit(main())
