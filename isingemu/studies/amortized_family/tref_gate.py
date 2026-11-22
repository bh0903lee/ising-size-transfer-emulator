"""Tref gate for the main run: every system 'refined' and |Tref/guess - 1| <= data.TREF_SANITY; prints the status
table. Usage: python tref_gate.py OUT_DIR (exit 1 on failure)."""
import json
import sys
from pathlib import Path

import isingemu  # noqa: E402

isingemu.use('amortized_family')
from fam import data  # noqa: E402

out = Path(sys.argv[1])
t = json.load(open(out / 'tref.json'))
bad = []
print(f'{"system":10s} {"status":12s} {"Tref":>8s} {"guess":>8s} {"ratio":>6s}')
for n, r in sorted(t.items(), key=lambda kv: kv[1].get('guess_ratio', 0)):
    print(f'{n:10s} {r["status"]:12s} {r["Tref"]:8.4f} {r["guess"]:8.4f} {r.get("guess_ratio", float("nan")):6.3f}')
    if r['status'] != 'refined' or not abs(r.get('guess_ratio', 99) - 1) <= data.TREF_SANITY:
        bad.append(n)
print('n =', len(t), 'bad =', bad)
sys.exit(1 if bad else 0)
