"""Pooled replication decision over contract seeds 0, 1, 2 (rule fixed in the preregistration before any replication
result). The pooled decision never trusts a stored prereg_decision.json. For every contract seed it
  1. re-verifies the run now with contract_decision.integrity (lock.verify + verify_truth_manifest + score.json binding)
     and re-derives the per-contract decision with contract_decision.decide from the current score.json;
  2. checks the run identity: the LOCK artifacts contain exactly the contract dir of the run's configuration and every
     net of that configuration is a locked code file;
  3. records sha256 of LOCK.json, TRUTH_MANIFEST.json and score.json; pooled() re-hashes these files and rejects any
     record whose files changed after verification;
  4. compares with a stored prereg_decision.json if one exists: a stored file made with --no-verify or with different
     numbers makes that contract ineligible.
Aggregation uses ONLY the 9 fixed keys {(contract 0, 1, 2) x (emu, emu_s2, emu_s3)}. A missing / unverifiable /
malformed contract counts as NO WIN and its 3 units as unavailable, better = false (fixed denominators 3 and 9).
The same rule code serves the temperature-gradient study (better iff delta > 0, headline CI lower > 0, comparable) and
the driven-protocols studies (better iff statistic < 0, headline CI upper < 0); TASK names the rule of this copy.
Usage: python pooled_decision.py OUT0 OUT1 OUT2 --out FILE [--no-code-hash]"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import traceback
from pathlib import Path

import isingemu

TASK = 'protocol'
CONTRACTS = (0, 1, 2)
UNITS = ('emu', 'emu_s2', 'emu_s3')
PLANNED_KEYS = tuple((k, u) for k in CONTRACTS for u in UNITS)
RULES = {'protocol': dict(sign=-1, head='upper'), 'inhomog': dict(sign=+1, head='lower')}
DECISION = {'protocol': 'studies/driven_protocols/contract_decision.py', 'inhomog': 'studies/temperature_gradient/contract_decision.py'}
STATUSES = ('win', 'no_win', 'primary_not_available', 'not_comparable')
VERIFIER = 'pooled_decision.verified_decision v2'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _decision_module(task):
    p = isingemu.path(DECISION[task])
    s = importlib.util.spec_from_file_location(f'contract_decision_{task}', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m, sha(p)


def _resolve(base, p):
    p = str(p)
    if p.startswith('${DATA}'):
        p = str(isingemu.data_root()) + p[len('${DATA}'):]
    p = Path(p); return p if p.is_absolute() else Path(base) / p


BASE = {'protocol': 'studies/driven_protocols', 'inhomog': 'studies/temperature_gradient'}


def default_spec(outs, task=TASK):
    """Identity of the 3 runs: run directory and its own cfg_effective.json; relative config paths resolve from the
    folder of the study script (as in the study code)."""
    return {k: dict(out=Path(o).resolve(), cfg=Path(o).resolve() / 'cfg_effective.json', base=isingemu.path(BASE[task]))
            for k, o in zip(CONTRACTS, outs)}


def identity_check(k, s, lock_rec):
    """Contract seed k <-> this LOCK: contract dir and nets of the run's configuration."""
    cfg = json.loads(Path(s['cfg']).read_text()); base = Path(s['base'])
    con = str(_resolve(base, cfg['contract']).resolve())
    nets = {os.path.realpath(_resolve(base, mc['net'])) for mc in cfg.get('kernels', {}).values() if mc.get('net')}
    prob = []
    if set(lock_rec.get('artifacts', {})) != {con}:
        prob.append(f'locked artifact dirs {sorted(lock_rec.get("artifacts", {}))} != expected contract {con}')
    miss = sorted(n for n in nets if n not in lock_rec.get('code', {}))
    if miss or not nets:
        prob.append(f'expected nets not locked: {miss or "no nets in config"}')
    for chk in s.get('extra_checks', ()):
        prob += chk(k, s, lock_rec)
    return prob


def _same_decision(a, b):
    keys = ('status', 'prereg_win', 'n_better', 'n_available')
    if any(a.get(x) != b.get(x) for x in keys):
        return False
    ha, hb = a.get('headline') or {}, b.get('headline') or {}
    if ha.get('point') != hb.get('point') or ha.get('ci95') != hb.get('ci95'):
        return False
    ua = [(r.get('unit'), r.get('delta'), r.get('better')) for r in a.get('units') or []]
    ub = [(r.get('unit'), r.get('delta'), r.get('better')) for r in b.get('units') or []]
    return ua == ub


def verified_decision(k, s, task=TASK, check_code=True):
    """Re-verify run k now and regenerate its decision. Never raises."""
    out = Path(s['out']); rec = dict(contract_seed=k, out=str(out), verifier=VERIFIER, verified_now=True)
    try:
        if not (out / 'LOCK.json').exists():
            return dict(rec, status='missing', eligible_reason='no LOCK.json (run missing or not locked)')
        if not (out / 'score.json').exists():
            return dict(rec, status='missing', eligible_reason='no score.json')
        P, psha = _decision_module(task)
        ok, info = P.integrity(out, check_code)
        score = json.loads((out / 'score.json').read_text())
        dec = P.decide(score, ok)
        lock_rec = json.loads((out / 'LOCK.json').read_text())
        idp = identity_check(k, s, lock_rec)
        rec.update(dec); rec['integrity'] = info
        rec['identity_problems'] = idp
        tm = out / 'truth' / 'TRUTH_MANIFEST.json'
        rec['provenance'] = dict(lock_sha256=sha(out / 'LOCK.json'), truth_manifest_sha256=sha(tm) if tm.exists() else None,
                                 score_sha256=sha(out / 'score.json'), config=str(s['cfg']), config_sha256=sha(s['cfg']),
                                 decision_script_sha256=psha, score_binding=score.get('binding', {}))
        st = out / 'prereg_decision.json'
        if st.exists():
            try:
                stored = json.loads(st.read_text())
            except Exception as e:  # noqa: BLE001
                stored = None; rec['stored_decision_problem'] = f'unreadable stored decision: {e}'
            if stored is not None:
                rec['stored_decision_sha256'] = sha(st)
                if (stored.get('integrity') or {}).get('skipped') is True:
                    rec['stored_decision_problem'] = 'stored prereg_decision.json was made with --no-verify'
                elif not _same_decision(stored, dec):
                    rec['stored_decision_problem'] = 'stored prereg_decision.json differs from the decision regenerated now'
                else:
                    rec['stored_decision_matches'] = True
        return rec
    except Exception as e:  # noqa: BLE001
        return dict(rec, status='verification_error', eligible_reason=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:])


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _eligible(r, task):
    """(ok, reason). A contract counts only if freshly verified, intact, well-formed and internally consistent."""
    rule = RULES[task]
    if not isinstance(r, dict):
        return False, 'missing'
    if r.get('verified_now') is not True or r.get('verifier') != VERIFIER:
        return False, 'not produced by verified_decision (stored/unverified decision is never trusted)'
    if r.get('status') not in STATUSES:
        return False, r.get('eligible_reason') or f'status {r.get("status")!r}'
    it = r.get('integrity') or {}
    if it.get('skipped') is True or not all(it.get(x) is True for x in ('lock_ok', 'truth_manifest_ok', 'binding_ok')):
        return False, f'integrity not verified: {it}'
    if r.get('identity_problems'):
        return False, f'identity: {r["identity_problems"]}'
    if r.get('stored_decision_problem'):
        return False, r['stored_decision_problem']
    pv = r.get('provenance') or {}; out = Path(r.get('out', ''))
    try:
        now = dict(lock_sha256=sha(out / 'LOCK.json'), truth_manifest_sha256=sha(out / 'truth' / 'TRUTH_MANIFEST.json'),
                   score_sha256=sha(out / 'score.json'))
    except Exception as e:  # noqa: BLE001
        return False, f'cannot re-hash run files: {e}'
    if any(pv.get(x) != v for x, v in now.items()):
        return False, 'LOCK/truth manifest/score changed after verification (stale record)'
    b = pv.get('score_binding') or {}
    if b.get('lock_sha256') != now['lock_sha256'] or b.get('truth_manifest_sha256') != now['truth_manifest_sha256']:
        return False, 'score binding does not match current lock / truth manifest'
    rows = r.get('units')
    if not isinstance(rows, list):
        return False, 'no unit rows'
    names = [x.get('unit') if isinstance(x, dict) else None for x in rows]
    if sorted(names, key=str) != sorted(UNITS) or len(names) != len(set(names)):
        return False, f'unit rows {names} != exactly {list(UNITS)} (duplicate / unknown / missing)'
    nb = 0
    for x in rows:
        d = x.get('delta')
        if x.get('better') is True and not (x.get('available') is True and _finite(d) and rule['sign'] * d > 0):
            return False, f'unit {x["unit"]}: better flag inconsistent with delta {d!r}'
        nb += x.get('better') is True
    ci = (r.get('headline') or {}).get('ci95')
    head = ci is not None and len(ci) == 2 and (_finite(ci[1]) and ci[1] < 0 if rule['head'] == 'upper' else _finite(ci[0]) and ci[0] > 0)
    win = bool(head and nb >= 2 and r.get('comparable', True) is not False)
    if bool(r.get('prereg_win')) != win or (r.get('status') == 'win') != win:
        return False, f'win flag inconsistent with the preregistered rule (recomputed {win})'
    return True, 'verified'


def pooled(decs, task=TASK):
    """decs: {contract_seed: record from verified_decision}. Pure aggregation over the 9 fixed keys."""
    decs = decs or {}; per = {}; units = []
    unknown = sorted(str(k) for k in decs if not (isinstance(k, int) and not isinstance(k, bool) and k in CONTRACTS))
    for k in CONTRACTS:
        r = decs.get(k); ok, why = _eligible(r, task)
        per[k] = dict(status=(r or {}).get('status', 'missing') if isinstance(r, dict) else 'missing', eligible=ok, reason=why,
                      win=bool(ok and r.get('prereg_win') is True),
                      provenance=(r or {}).get('provenance') if isinstance(r, dict) else None)
        rows = {x['unit']: x for x in r['units']} if ok else {}
        for u in UNITS:
            x = rows.get(u); av = bool(ok and x and x.get('available') is True and _finite(x.get('delta')))
            units.append(dict(contract_seed=k, unit=u, delta=x['delta'] if av else None, available=av,
                              better=bool(av and x.get('better') is True and RULES[task]['sign'] * x['delta'] > 0)))
    assert [(u['contract_seed'], u['unit']) for u in units] == list(PLANNED_KEYS)
    n_win = sum(v['win'] for v in per.values()); rep = per[1]['win'] + per[2]['win']
    return dict(rule='pooled win iff >= 2 of 3 contract seeds win by the preregistered per-contract rule (fixed denominator 3); '
                     'only freshly re-verified runs count', task=task, verifier=VERIFIER,
                per_contract=per, n_contract_wins=n_win, pooled_win=n_win >= 2,
                replication=('replicated (s1 and s2 both win)' if rep == 2 else 'partially replicated (one of s1, s2 wins)' if rep == 1 else 'not replicated'),
                units=units, n_units_planned=len(PLANNED_KEYS), n_units_better=sum(u['better'] for u in units),
                n_units_available=sum(u['available'] for u in units), unknown_contract_keys_ignored=unknown,
                note='Unit counts are descriptive (fixed denominator 9).')


def build(spec, task=TASK, check_code=True):
    return {k: verified_decision(k, spec[k], task, check_code) for k in CONTRACTS}


def main(argv=None, task=TASK):
    av = list(sys.argv[1:] if argv is None else argv)
    check_code = '--no-code-hash' not in av; av = [a for a in av if a != '--no-code-hash']
    if '--out' not in av:
        sys.exit(__doc__)
    i = av.index('--out'); dst = Path(av[i + 1]); outs = av[:i] + av[i + 2:]
    if len(outs) != 3:
        sys.exit('need exactly three run directories (contract seeds 0, 1, 2)')
    recs = build(default_spec(outs, task), task, check_code); r = pooled(recs, task); r['records'] = recs
    dst.write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: v for k, v in r.items() if k not in ('units', 'records')}, indent=1, default=str))


if __name__ == '__main__':
    main()
