"""Monte Carlo check of the family F rule with the ACTUAL scoring functions.

Gaussian model per temperature (nT temperatures; per-T variance v_T of the truth estimate and of each emulator):
  truth estimate  t  ~ N(0, v)
  amortised       A  = r + eA,          eA ~ N(0, v)      (constant bias r = amortised RMS error)
  framesonly      F  = (r + gap) + eF,  eF ~ N(0, v)      (RMS error r + gap; gap = eps_rms = 0.01 is the boundary)
Scored exactly as run.py does: amortised method score on the common mask (excess_ci with v_pred + v_truth), pair
(framesonly, amortised) through delta_ci, then score._f_holds with the rule and the precondition amortised RMS <= 0.05.
'plugin_old' is the naive plug-in rule sqrt(max(am + Delta_hi, 0)) - sqrt(max(am, 0)) < eps, tabulated for comparison
only (it is not a rule option of score.M6_RULES).
Also: decision_mc() simulates the final 80%-of-units family decision (score.m6_decision; m6 = identifier of the
trajectory-inference decision rule) for a main-like unit count.
Output: m6_rule_check.json in the output directory. Usage: python trajectory_rule_check.py [n_trials] [--out DIR]
(default DIR: $ISEMU_WORK/amortized_family)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import isingemu  # noqa: E402

isingemu.use('amortized_family')
from fam import score  # noqa: E402

GAPS = (0., .005, .01, .0105, .011, .02)
RS = (0., .005, .02, .04)
VS = (2e-6, 2e-5)


def variances(v, nT, heterogeneous):
    vv = np.full(nT, v)
    if heterogeneous:
        vv[0] = 10 * v  # the first (critical) temperature ten times noisier
    return vv


def unit_pair(rng, r, gap, vv):
    """One scored unit: returns (pair dict as run.py stores it, amortised RMS on the mask)."""
    nT = len(vv)
    t = rng.normal(size=nT) * np.sqrt(vv)
    A = r + rng.normal(size=nT) * np.sqrt(vv)
    F = r + gap + rng.normal(size=nT) * np.sqrt(vv)
    dA, dF = A - t, F - t
    ex_am, ci_am = score.excess_ci(dA, 2 * vv)
    d_am = float(np.sqrt(np.mean(dA * dA)))
    _, ci = score.delta_ci(dF, vv, dA, vv, vv, F - A)
    return dict(delta_D2ex_U4_ci=ci, D2ex_U4_b=ex_am, D2ex_U4_b_ci=ci_am, D_U4_b=d_am, status='ok', stationarity_ok=True)


def plugin_old(p, eps):
    am, hi = p['D2ex_U4_b'], p['delta_D2ex_U4_ci'][1]
    return p['D_U4_b'] <= .05 and math.sqrt(max(am + hi, 0)) - math.sqrt(max(am, 0)) < eps


def pass_rates(rules, r_values=RS, gaps=GAPS, nT=5, v=2e-6, heterogeneous=False, n_trials=2000, seed=20261015):
    rng = np.random.default_rng(seed)
    vv = variances(v, nT, heterogeneous)
    out = {}
    for r in r_values:
        for gap in gaps:
            hits = {name: 0 for name in rules}
            hits['plugin_old'] = 0
            for _ in range(n_trials):
                p = unit_pair(rng, r, gap, vv)
                for name, rule in rules.items():
                    rr = dict(score.M6_RULES, **rule)
                    if p['D_U4_b'] <= rr['amortised_rms_max'] and score._f_holds(p, rr):
                        hits[name] += 1
                hits['plugin_old'] += plugin_old(p, .01)
            for name, h in hits.items():
                out.setdefault(name, {})[f'r{r}_gap{gap}'] = h / n_trials
    return out


def decision_mc(gap, r=0., v=2e-6, n_targets=7, n_seeds=3, n_reps=5, sizes=(32, 64), n_trials=300, seed=1,
                heterogeneous=False):
    """Final family verdict rate when EVERY F unit sits at the given true gap and every T unit truly satisfies T.
    Units: n_targets interp holdouts x n_seeds x n_reps at each size (main: 7 x 3 x 5 = 105 per size)."""
    rng = np.random.default_rng(seed)
    vv = variances(v, 5, heterogeneous)
    split = {f'T{k}': 'interp' for k in range(n_targets)}
    verdicts = {}
    for _ in range(n_trials):
        pairs = []
        for L in sizes:
            for k in range(n_targets):
                for s in range(n_seeds):
                    for rep in range(n_reps):
                        p = unit_pair(rng, r, gap, vv)
                        pairs.append(dict(p, target=f'T{k}', L=L, a=f'family_amortised_framesonly_s{s}_r{rep}',
                                          b=f'family_amortised_s{s}_r{rep}'))
                        pairs.append(dict(p, target=f'T{k}', L=L, a=f'family_amortised_tonly_s{s}_r{rep}',
                                          b=f'family_amortised_s{s}_r{rep}', delta_D2ex_U4_ci=[1e-3, 2e-3]))  # T holds
        vd = score.m6_decision(pairs, split, dict(sizes=list(sizes)))['verdict']
        verdicts[vd] = verdicts.get(vd, 0) + 1
    return {k: c / n_trials for k, c in verdicts.items()}


if __name__ == '__main__':
    argv = sys.argv[1:]
    out_dir = isingemu.work_path('amortized_family')
    if '--out' in argv:
        i = argv.index('--out'); out_dir = Path(argv[i + 1]); del argv[i:i + 2]
    n = int(argv[0]) if argv else 2000
    rules = dict(rms_gap=dict(f_rule='rms_gap'), abs_D2ex=dict(f_rule='abs_D2ex'), relative=dict(f_rule='relative'))
    res = {}
    for v in VS:
        for het in (False, True):
            key = f'v{v}' + ('_hetero' if het else '')
            res[key] = pass_rates(rules, v=v, heterogeneous=het, n_trials=n)
            print(key, flush=True)
            for name, d in res[key].items():
                print(f'  {name:10s}', {k: round(x, 3) for k, x in d.items()}, flush=True)
    res['decision_mc'] = {f'gap{g}_r{r}': decision_mc(g, r=r, n_trials=200) for g in (0., .005, .01) for r in (0., .02)}
    res['decision_mc']['gap0.01_r0_hetero'] = decision_mc(.01, heterogeneous=True, n_trials=200)
    print('decision_mc', res['decision_mc'])
    res['note'] = ('F pass rate per unit; gap = framesonly RMS - amortised RMS (0.01 = boundary); r = amortised RMS; '
                   'v = per-T variance (2e-6 ~ main chain 192 near Tc, 2e-5 ~ smoke chain 24); hetero: first T 10x noisier. '
                   'plugin_old = rejected plug-in rule (earlier version). decision_mc: final verdict rates, 105 units/size.')
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_dir / 'm6_rule_check.json', 'w'), indent=1)


def decision_b4(r, gap, tonly_r, oracle_r, rules, v=2e-6, n_targets=7, n_seeds=3, trials=100, seed=4):
    """Final family verdict rate for a precondition option. Units as in main: L32 7 x 3 x 5 = 105,
    L64 7 x 3 x 1 = 21 (restrict). Amortised RMS r, framesonly r + gap, tonly RMS tonly_r, oracle RMS oracle_r
    (all constant biases, Gaussian, per-T variance v, shared truth)."""
    rng = np.random.default_rng(seed)
    vv = np.full(5, v)
    split = {f'T{k}': 'interp' for k in range(n_targets)}
    out = {}
    for _ in range(trials):
        pairs = []
        for L, reps in ((32, 5), (64, 1)):
            for k in range(n_targets):
                for s in range(n_seeds):
                    for rep in range(reps):
                        t = rng.normal(size=5) * np.sqrt(vv)
                        A = r + rng.normal(size=5) * np.sqrt(vv)
                        Fo = r + gap + rng.normal(size=5) * np.sqrt(vv)
                        To = tonly_r + rng.normal(size=5) * np.sqrt(vv)
                        O = oracle_r + rng.normal(size=5) * np.sqrt(vv)
                        dA = A - t
                        exA, ciA = score.excess_ci(dA, 2 * vv)
                        exO, _ = score.excess_ci(O - t, 2 * vv)
                        base = dict(target=f'T{k}', L=L, status='ok', stationarity_ok=True, D2ex_U4_b=exA,
                                    D2ex_U4_b_ci=ciA, D_U4_b=float(np.sqrt(np.mean(dA * dA))))
                        for name, X in (('framesonly', Fo), ('tonly', To)):
                            _, ci = score.delta_ci(X - t, vv, dA, vv, vv, X - A)
                            pairs.append(dict(base, a=f'family_amortised_{name}_s{s}_r{rep}', b=f'family_amortised_s{s}_r{rep}',
                                              delta_D2ex_U4_ci=ci))
                        if rep == 0:
                            pairs.append(dict(target=f'T{k}', L=L, status='ok', a=f'family_amortised_s{s}_r0',
                                              b=f'family_oracle_s{s}_r0', D2ex_U4_b=exO))
        vd = score.m6_decision(pairs, split, dict(rules, sizes=[32, 64]))['verdict']
        out[vd] = out.get(vd, 0) + 1
    return {k: c / trials for k, c in out.items()}


B4_OPTIONS = dict(abs_005=dict(precondition='abs', amortised_rms_max=.05),
                  a_abs_002=dict(precondition='abs', amortised_rms_max=.02),
                  b_oracle_k2=dict(precondition='oracle_relative', kappa_oracle=2., eps_abs_oracle=1e-4),
                  b_oracle_k2_eps4e4=dict(precondition='oracle_relative', kappa_oracle=2., eps_abs_oracle=4e-4))


def b4_table(trials=100):
    res = {}
    for name, rules in B4_OPTIONS.items():
        row = {f'gap0_r{r}': decision_b4(r, 0., r + .03, 0., rules, trials=trials).get('trajectory_inference_supported', 0.)
               for r in (0., .01, .02)}
        row['both_bad_r045_tonly065'] = decision_b4(.045, 0., .065, 0., rules, trials=trials).get('trajectory_inference_supported', 0.)
        row['gap0_r02_oracle_r015'] = decision_b4(.02, 0., .05, .015, rules, trials=trials).get('trajectory_inference_supported', 0.)
        res[name] = row
        print(name, row, flush=True)
    return res
