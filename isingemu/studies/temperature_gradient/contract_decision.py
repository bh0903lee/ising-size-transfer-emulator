"""Preregistered per-contract decision of the temperature-gradient study (reads outputs only; the scorer is untouched).
Rule (preregistration): emu better than lea_fair (gentle, site truth, E_a) iff the headline paired delta
lea_fair - emu has 95% CI lower > 0 AND at least 2 of the 3 PLANNED independent model-seed units (emu, emu_s2, emu_s3)
have delta > 0. Fixed denominator (missing unit / failed integrity = not better). Truth 'nonstationary' on the primary
geometry -> 'not_comparable'. The 2 temperature-prior variants of the seed-1 checkpoint (emuorig, emunull1) are
reported SEPARATELY and never counted as independent units.
Usage: python contract_decision.py OUT [--no-verify] [--no-code-hash]  -> OUT/prereg_decision.{json,md}"""
import json
import sys
from pathlib import Path

import isingemu

isingemu.use('temperature_gradient')
PLANNED = ['emu', 'emu_s2', 'emu_s3']; PRIOR_VARIANTS = ['emuorig', 'emunull1']; HEADLINE = 'emu'; MIN_BETTER = 2


def integrity(out, check_code=True):
    from h2hlib import lock
    v = lock.verify(out / 'LOCK.json', out, check_code=check_code); t = lock.verify_truth_manifest(out, v['lock_sha256'])
    b = json.loads((out / 'score.json').read_text()).get('binding', {})
    ok = v['ok'] and t['ok'] and b.get('lock_sha256') == v['lock_sha256'] and b.get('truth_manifest_sha256') == t.get('manifest_sha256')
    return ok, dict(lock_ok=v['ok'], truth_manifest_ok=t['ok'], binding_ok=ok)


def decide(score, integrity_ok=True):
    pr = score.get('primary_result') or {}; dist = pr.get('distribution_over_variants') or {}
    units = {u['method']: u for u in dist.get('units', [])}

    def row(m):
        u = units.get(m, {}); d = u.get('delta') if integrity_ok else None
        return dict(unit=m, delta=d, ci95=u.get('ci95') if integrity_ok else None, available=d is not None, better=d is not None and d > 0)
    rows = [row(m) for m in PLANNED]; prior = [row(m) for m in PRIOR_VARIANTS]
    avail = [r for r in rows if r['available']]; nb = sum(r['better'] for r in rows)
    hd = (pr.get('delta') or {}) if integrity_ok else {}; ci = hd.get('ci95')
    head_ok = ci is not None and ci[0] is not None and ci[0] > 0; comparable = pr.get('comparable', True)
    win = bool(integrity_ok and comparable and head_ok and nb >= MIN_BETTER)
    status = ('integrity_failed' if not integrity_ok else 'not_comparable' if not comparable else 'win' if win else 'no_win')
    return dict(rule=f'headline ({HEADLINE}) lea_fair - emu CI lower > 0 AND n_better >= {MIN_BETTER} of n_planned={len(PLANNED)} model seeds (fixed denominator)',
                status=status, prereg_win=win, comparable=comparable, headline=dict(point=hd.get('delta'), ci95=ci, ci_lower_above_0=head_ok),
                n_planned=len(PLANNED), n_better=nb, n_available=len(avail), n_unavailable=len(PLANNED) - len(avail),
                frac_better_of_planned=nb / len(PLANNED),
                frac_better_given_available=(sum(r['better'] for r in avail) / len(avail)) if avail else None, units=rows,
                prior_variants_separate=prior,
                note='prior variants (same seed-1 checkpoint, other temperature priors) are a sensitivity check, not replication units; '
                     'frac_better_given_available is descriptive only')


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve(); sc = json.loads((out / 'score.json').read_text())
    ok, info = (True, dict(skipped=True)) if '--no-verify' in sys.argv else integrity(out, '--no-code-hash' not in sys.argv)
    r = dict(decide(sc, ok), integrity=info); (out / 'prereg_decision.json').write_text(json.dumps(r, indent=1))
    md = [f"# Temperature-gradient preregistered decision: **{r['status']}**", '', f"rule: {r['rule']}", '',
          f"headline: point {r['headline']['point']}, CI {r['headline']['ci95']}; n_better/n_planned {r['n_better']}/{r['n_planned']}; "
          f"available {r['n_available']}, unavailable {r['n_unavailable']}; frac_better_given_available {r['frac_better_given_available']} (descriptive)",
          f"prior variants (separate): {[(x['unit'], x['delta']) for x in r['prior_variants_separate']]}", '', f"integrity: {r['integrity']}", '', r['note']]
    (out / 'prereg_decision.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
