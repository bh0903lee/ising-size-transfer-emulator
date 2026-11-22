"""Preregistered per-contract decision of the driven-protocols study (reads outputs only; the scorer is untouched).
Rule (preregistration): emu better than fss_t iff the headline statistic |rel_emu| - |rel_fss_t| (hyst L128
A_m_rel) has 95% CI upper < 0 AND at least 2 of the 3 PLANNED units (emu, emu_s2, emu_s3) have statistic < 0.
Fixed denominator: an unavailable unit (not periodic-stationary, missing) or a failed integrity check counts as NOT
better. Reported separately: n_better / n_planned, n_available, n_unavailable, frac_better_given_available (descriptive
only). Usage: python contract_decision.py OUT [--no-verify] [--no-code-hash]  -> OUT/prereg_decision.{json,md}"""
import json
import sys
from pathlib import Path

import isingemu

isingemu.use('driven_protocols')
PLANNED = ['emu', 'emu_s2', 'emu_s3']; HEADLINE = 'emu'; MIN_BETTER = 2


def integrity(out, check_code=True):
    from h2hlib import lock
    v = lock.verify(out / 'LOCK.json', out, check_code=check_code); t = lock.verify_truth_manifest(out, v['lock_sha256'])
    b = json.loads((out / 'score.json').read_text()).get('binding', {})
    ok = v['ok'] and t['ok'] and b.get('lock_sha256') == v['lock_sha256'] and b.get('truth_manifest_sha256') == t.get('manifest_sha256')
    return ok, dict(lock_ok=v['ok'], truth_manifest_ok=t['ok'], binding_ok=ok)


def decide(score, integrity_ok=True):
    pr = score.get('primary_result') or {}; dist = pr.get('distribution_over_units') or {}
    units = {u['method']: u for u in dist.get('units', [])}
    rows = []
    for m in PLANNED:
        u = units.get(m, {}); d = u.get('delta') if integrity_ok else None
        rows.append(dict(unit=m, delta=d, ci95=u.get('ci95') if integrity_ok else None, available=d is not None, better=d is not None and d < 0))
    avail = [r for r in rows if r['available']]; nb = sum(r['better'] for r in rows)
    ci = pr.get('ci95') if integrity_ok else None
    head_ok = ci is not None and ci[1] is not None and ci[1] < 0
    win = bool(head_ok and nb >= MIN_BETTER)
    status = ('integrity_failed' if not integrity_ok else 'primary_not_available' if ci is None else 'win' if win else 'no_win')
    return dict(rule=f'headline ({HEADLINE}) CI upper < 0 AND n_better >= {MIN_BETTER} of n_planned={len(PLANNED)} (fixed denominator)',
                status=status, prereg_win=win, headline=dict(point=pr.get('point') if integrity_ok else None, ci95=ci, ci_upper_below_0=head_ok,
                                                             primary_status=pr.get('status')),
                n_planned=len(PLANNED), n_better=nb, n_available=len(avail), n_unavailable=len(PLANNED) - len(avail),
                frac_better_of_planned=nb / len(PLANNED),
                frac_better_given_available=(sum(r['better'] for r in avail) / len(avail)) if avail else None, units=rows,
                note='frac_better_given_available is descriptive only and is NOT the pre-registered rule; not available -> reported as-is, no rerun')


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve(); sc = json.loads((out / 'score.json').read_text())
    ok, info = (True, dict(skipped=True)) if '--no-verify' in sys.argv else integrity(out, '--no-code-hash' not in sys.argv)
    r = dict(decide(sc, ok), integrity=info); (out / 'prereg_decision.json').write_text(json.dumps(r, indent=1))
    md = [f"# Driven-protocols preregistered decision: **{r['status']}**", '', f"rule: {r['rule']}", '',
          f"headline: point {r['headline']['point']}, CI {r['headline']['ci95']}; n_better/n_planned {r['n_better']}/{r['n_planned']}; "
          f"available {r['n_available']}, unavailable {r['n_unavailable']}; frac_better_given_available {r['frac_better_given_available']} (descriptive)",
          '', f"integrity: {r['integrity']}", '', r['note']]
    (out / 'prereg_decision.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
