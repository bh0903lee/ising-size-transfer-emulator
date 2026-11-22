"""Check every manuscript number against the released files.

  python -m verify.verify_all --level 1    released aggregates and the contract-0 periodic extract (git only, CPU, numpy/scipy)
  python -m verify.verify_all --level 2    adds lock/hash integrity and recomputation from all extracts (record A)
  python -m verify.verify_all --level 2 --from-arrays   also rebuilds the contract-0 periodic extract from the archived arrays

Environment: ISEMU_RESULTS (default <repo>/results), ISEMU_RECORDS (default <repo>/records), ISEMU_ARCHIVE (unpacked
record A, default <repo>/data/archive).
Exit status 0 only if no expected value disagrees and nothing required at the chosen level is missing.
"""
import argparse
import importlib
import json
import sys
import time
import traceback

from verify.common import VERIFY, Missing, close, fmt_value, typed_matches

STUDIES = ['tdgl', 'potts', 'backbones', 'xi', 'factorial', 'family', 'various', 'cost', 'scope']
TYPED = ['typed']


def load_expected():
    return json.loads((VERIFY / 'expected_values.json').read_text())


def run_modules(names, level, report):
    got, errors = {}, {}
    for name in names:
        t0 = time.time()
        try:
            mod = importlib.import_module(f'verify.studies.{name}')
            out = mod.values(level=level) if 'level' in mod.values.__code__.co_varnames else mod.values()
            for k, e in out.items():
                got[k] = e
            report(f'  {name:<10} {len(out):5d} values  {time.time() - t0:5.1f} s')
        except Missing as m:
            errors[name] = f'missing file: {m}'
            report(f'  {name:<10} MISSING {m}')
        except Exception as ex:  # a broken route is reported, not hidden
            errors[name] = f'{type(ex).__name__}: {ex}'
            report(f'  {name:<10} ERROR {type(ex).__name__}: {ex}')
            traceback.print_exc(limit=3)
    return got, errors


def check_script(exp, got, level):
    ok, bad, absent = [], [], []
    for k, e in exp['script'].items():
        if e['kind'] == 'parameter' or 'unverified' in e:
            continue
        if e.get('level', 1) > level:
            continue
        if k not in got:
            absent.append(k)
            continue
        g = got[k]
        v, fmt = (g['v'], g.get('fmt', e['fmt'])) if isinstance(g, dict) else (g, e['fmt'])
        try:
            disp = fmt_value(v, e['fmt'])
        except Exception as ex:
            bad.append((k, e['display'], f'format error {ex}'))
            continue
        if disp != e['display'] or not close(v, e['value'], e.get('tol', 1e-9)) or fmt != e['fmt']:
            bad.append((k, e['display'], f'{disp} (value {v!r}, expected {e["value"]!r})'))
        else:
            ok.append(k)
    return ok, bad, absent


def check_typed(exp, got, level=1):
    ok, bad, absent = [], [], []
    for t in exp['typed']:
        rs = t.get('routes')
        if not rs or t.get('level', 1) > level:
            continue
        miss = [r for r in rs if r not in got]
        if miss:
            absent.append(f"{t['id']} ({', '.join(miss)})")
            continue
        wrong = []
        for r in rs:
            v = got[r]['v'] if isinstance(got[r], dict) else got[r]
            if not typed_matches(v, t['text']):
                wrong.append(f'{v!r} via {r}')
        if wrong:
            bad.append((t['id'], t['text'], '; '.join(wrong)))
        else:
            ok.append(t['id'])
    return ok, bad, absent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--level', type=int, choices=(1, 2), default=1)
    ap.add_argument('--from-arrays', action='store_true', help='level 2: rebuild the contract-0 periodic extract from arrays')
    ap.add_argument('--only', nargs='*', help='restrict to these study modules')
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args(argv)
    out = print
    exp = load_expected()
    t0 = time.time()
    out(f'verification level {a.level}; manuscript snapshot {exp["manuscript_commit"][:8]}')
    out('recomputing values from released files:')
    got, errors = run_modules(a.only or STUDIES + TYPED, a.level, out)
    fail = False
    s_ok, s_bad, s_abs = check_script(exp, got, a.level)
    t_ok, t_bad, t_abs = check_typed(exp, got, a.level)
    S = exp['script']
    npar = sum(1 for e in S.values() if e['kind'] == 'parameter')
    nunv = sum(1 for e in S.values() if e['kind'] != 'parameter' and 'unverified' in e)
    nl2 = sum(1 for e in S.values() if e.get('level', 1) > a.level and 'unverified' not in e)
    out(f'script-made values ({len(S)}): {len(s_ok)} agree, {len(s_bad)} disagree, {len(s_abs)} not recomputed; '
        f'{npar} values from planning documents, {nunv} without route (verify/UNVERIFIED.md)'
        + (f', {nl2} need level 2' if nl2 else ''))
    routed = [t for t in exp['typed'] if t.get('routes')]
    out(f'typed values with a route: {len(t_ok)} agree, {len(t_bad)} disagree, {len(t_abs)} not recomputed '
        f'(of {len(routed)}); without route: see verify/UNVERIFIED.md')
    for k, d, g in s_bad + t_bad:
        out(f'  DISAGREE {k}: manuscript {d}, recomputed {g}')
        fail = True
    for k in s_abs + t_abs:
        if a.verbose or len(s_abs) + len(t_abs) < 60:
            out(f'  NOT RECOMPUTED {k}')
        fail = True
    if a.level >= 1:
        from verify import extracts
        fail |= not extracts.headline(out, level=a.level)
    if a.level == 2:
        from verify import locks
        fail |= not locks.check_all(out)
        fail |= not extracts.check_all(out, from_arrays=a.from_arrays)
    if errors:
        fail = True
    out(f'{"FAIL" if fail else "PASS"} ({time.time() - t0:.0f} s)')
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main())
