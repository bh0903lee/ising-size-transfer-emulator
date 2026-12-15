"""Shared helpers for the legacy-number sources (legacy_*.py, migration of 2026-12-05, Audit re-audit R12).

Not a source itself (not listed in build_numbers.SOURCES). Each legacy_*.py module
  * reads only frozen result files through pinned(path, sha256): the bytes must hash to the pinned sha256, otherwise the
    build stops (a rescore or an edit of a frozen file can never change a manuscript number silently);
  * registers values through Rec.put(key, value, fmt, src, typed=...): `typed` is the text that was hand-typed in the
    manuscript before the migration; the formatted value must reproduce it exactly, so the routing changes no number;
  * marks every deliberate departure from the typed text with Rec.put(..., was=old_text, why=reason): the formatted value
    must then differ from old_text, and the pair is kept in Rec.changes (listed in
    paper/manuscript/review/final_audit_20261205/LEGACY_NUMBERS_MIGRATION.md).

Rounding: fmt is a Python format spec (round-half-even on the binary value, i.e. ordinary correct rounding). Where the
original document rounded half-up from a stored decimal (e.g. 0.125 -> 0.13), the source applies half_up(v, nd) first and
says so in src.
"""
import csv
import hashlib
import io
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
WORDS = 'zero one two three four five six seven eight nine ten eleven twelve'.split()


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def pinned_bytes(p, h):
    b = (ROOT / p).read_bytes()
    assert hashlib.sha256(b).hexdigest() == h, f'{p} changed since the legacy-number migration (pinned sha256 {h[:12]}...)'
    return b


def pinned(p, h):
    """Parsed JSON of a frozen file whose sha256 must equal h."""
    return json.loads(pinned_bytes(p, h))


def pinned_text(p, h):
    return pinned_bytes(p, h).decode()


def pinned_csv(p, h):
    return list(csv.DictReader(io.StringIO(pinned_text(p, h))))


def half_up(v, nd):
    """v rounded half-up to nd decimals from its shortest decimal repr (the rule used by some of the original docs)."""
    return float(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt_text(v, fmt):
    if fmt == 'w':
        return WORDS[v]
    if fmt == 'x1':
        m, e = f'{v:.1e}'.split('e')
        return f'{m}\\times10^{{{int(e)}}}'
    return format(v, fmt)


class Rec:
    """Collects {key: dict(v, fmt, src)} for one source module, with typed/was checks."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.V = {}
        self.changes = []   # (key, old_text, new_text, reason)

    def put(self, k, v, fmt, src, typed=None, was=None, why=None):
        key = f'{self.prefix}.{k}'
        assert key not in self.V, key
        if fmt in ('d', 'w') or (isinstance(v, int) and not isinstance(v, bool)):
            assert float(v) == int(v), (key, v)
            v = int(v)
        else:
            v = float(v)
        t = fmt_text(v, fmt)
        if was is not None:
            assert why and t != was, (key, t, was)
            self.changes.append((key, was, t, why))
        else:
            assert typed is not None, f'{key}: typed text missing (every legacy value is checked against its typed form)'
            assert t == typed, (key, t, typed)
        self.V[key] = dict(v=v, fmt=fmt, src=src)
        return v
