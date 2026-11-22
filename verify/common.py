"""Shared helpers for the verification package: repository paths, loaders, number formatting and comparison."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VERIFY = Path(__file__).resolve().parent
WORDS = 'zero one two three four five six seven eight nine ten eleven twelve'.split()


def results_root():
    return Path(os.environ.get('ISEMU_RESULTS', REPO / 'results'))


def records_root():
    return Path(os.environ.get('ISEMU_RECORDS', REPO / 'records'))


def archive_root():
    """Root of the unpacked verification record (record A); required for level 2."""
    p = os.environ.get('ISEMU_ARCHIVE')
    return Path(p) if p else REPO / 'data' / 'archive'


def archive_path(sub):
    """A folder of record A: <archive>/<sub>, or <archive>/A_verification/<sub> when the record is unpacked there."""
    a = archive_root()
    for c in (a / sub, a / 'A_verification' / sub):
        if c.exists():
            return c
    return a / sub


class Missing(Exception):
    """A file needed by a route is not present (reported, not treated as a mismatch)."""


def rpath(rel):
    p = results_root() / rel
    if not p.exists():
        raise Missing(str(rel))
    return p


def J(rel):
    return json.loads(rpath(rel).read_text())


def JL(rel):
    return [json.loads(l) for l in rpath(rel).read_text().splitlines() if l.strip()]


def CSV(rel):
    with rpath(rel).open(newline='') as f:
        return list(csv.DictReader(f))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sci(x):
    m, e = f'{x:.1e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'


def fmt_value(v, fmt):
    """Display string of a value under a manuscript format: Python spec, 'w' (word for 0-12), 'x1' (power of ten).
    Digit grouping (',.0f') is shown with commas; the manuscript's thin spaces are normalized to commas."""
    if fmt == 'w':
        return WORDS[int(v)]
    if fmt == 'x1':
        return sci(v)
    if fmt.endswith('d'):
        if isinstance(v, float):
            if v != int(v):
                raise ValueError(f'non-integer value {v} with integer format')
            v = int(v)
    return format(v, fmt)


def normalize_display(t):
    t = t.strip()
    if t.startswith('\\ensuremath{') and t.endswith('}'):
        t = t[len('\\ensuremath{'):-1]
    return t.replace('\\,', ',')


def close(a, b, rel=1e-9, abs_=1e-12):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), abs_)


def decimals(text):
    t = text.replace(',', '').lstrip('+-−')
    return len(t.split('.')[1]) if '.' in t else 0


def typed_matches(value, text, kind='half_ulp'):
    """A hand-typed manuscript number matches a recomputed value if it equals the value rounded to the displayed
    precision (half a unit in the last digit, with a small allowance for binary rounding); counts match exactly."""
    t = text.replace(',', '').replace('−', '-')
    shown = float(t)
    if kind == 'exact':
        return float(value) == shown
    d = decimals(text)
    return abs(float(value) - shown) <= 0.5 * 10 ** (-d) * (1 + 1e-9) + 1e-12
