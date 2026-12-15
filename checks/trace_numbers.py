"""For every study of the table: how many of the paper's printed numbers occur, unrounded, as a numeric value in the
study's processed result files (results/studies/<folder>/). Numbers that the paper derives (differences, ratios, means,
counts, intervals) do not occur verbatim; numbers/recompute.py recomputes those where its inputs are included."""
import gzip
import json
import math

from _common import PAPER, ROOT
from study_map import STUDIES


def leaves(x, out):
    if isinstance(x, dict):
        for v in x.values():
            leaves(v, out)
    elif isinstance(x, list):
        for v in x:
            leaves(v, out)
    elif isinstance(x, float) and math.isfinite(x) and x != 0.0:
        out.add(float(f'{x:.12g}'))


def folder_values(folder):
    out = set()
    for p in (ROOT / 'studies' / folder).rglob('*.json*'):
        try:
            d = json.load(gzip.open(p, 'rt')) if p.suffix == '.gz' else json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        leaves(d, out)
    return out


def main():
    paper = {k: float(f"{e['value']:.12g}") for k, e in PAPER.items()
             if isinstance(e['value'], float) and math.isfinite(e['value']) and e['value'] != 0.0}
    cache, seen = {}, set()
    print(f'{len(paper)} non-integer paper numbers')
    for group, rows in STUDIES:
        print(f'\n{group}')
        for name, folders in rows:
            vals = set()
            for f in folders:
                if f not in cache:
                    cache[f] = folder_values(f)
                vals |= cache[f]
            hit = {k for k, v in paper.items() if v in vals}
            seen |= hit
            print(f'  {name:70s} {len(hit):5d}')
    print(f'\npaper numbers found verbatim in the included results: {len(seen)} of {len(paper)}')


if __name__ == '__main__':
    main()
