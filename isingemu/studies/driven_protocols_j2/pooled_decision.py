"""Pooled decision of the J2 variant over contract seeds 0, 1, 2 with the same rule code as the nearest-neighbour
driven-protocols replication (driven_protocols/pooled_decision.py): every run is re-verified now (lock + truth manifest
+ score binding) and its per-contract decision is re-derived with driven_protocols/contract_decision.py; the run
identity (contract dir and nets of its configuration) is checked against its LOCK.json. Only the 9 fixed keys
{(s0, s1, s2) x (emu, emu_s2, emu_s3)} are aggregated; anything missing or unverifiable counts as no win / unavailable.
Pooled win iff >= 2 of 3 contract seeds win (fixed denominators 3, 9).
Usage: python pooled_decision.py OUT0 OUT1 OUT2 --out FILE [--no-code-hash]
       (OUTk = the protocol-stage output directory of J2 contract k)"""
import importlib.util
import json
import sys
from pathlib import Path

import isingemu

_s = importlib.util.spec_from_file_location('pd', isingemu.path('studies/driven_protocols/pooled_decision.py'))
P = importlib.util.module_from_spec(_s); _s.loader.exec_module(P)
assert P.TASK == 'protocol'                       # driven-protocols rule: better iff statistic < 0, headline CI upper < 0


def decide(outs, check_code=True):
    recs = P.build(P.default_spec(outs, 'protocol'), 'protocol', check_code); r = P.pooled(recs, 'protocol')
    r.pop('replication'); r['note'] = 'J050: no contract seed decided before this registration'; r['records'] = recs
    return r


def main(argv=None):
    av = list(sys.argv[1:] if argv is None else argv)
    check_code = '--no-code-hash' not in av; av = [a for a in av if a != '--no-code-hash']
    if '--out' not in av:
        sys.exit(__doc__)
    i = av.index('--out'); dst = Path(av[i + 1]); outs = av[:i] + av[i + 2:]
    if len(outs) != 3:
        sys.exit('need exactly three run directories (contract seeds 0, 1, 2)')
    r = decide(outs, check_code); dst.write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: v for k, v in r.items() if k not in ('units', 'records')}, indent=1, default=str))


if __name__ == '__main__':
    main()
