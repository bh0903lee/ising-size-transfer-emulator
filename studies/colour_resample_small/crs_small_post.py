"""EXP-2 colour_resample_small: post-processing (CPU). Reads a finished (or partial, --partial) OUT of crs_small.py.

  python -B crs_small_post.py score  --out OUT [--partial]   -> OUT/score.json, OUT/score.md
  python -B crs_small_post.py anchor --out OUT               -> OUT/anchor/anchor.json (sanity anchor of the smoke run)

Metrics are the frozen scorer's (driven_xi/dxi.py, imported, same as the L = 128 experiment E3):
  m2_ratio    window-mean <m^2> of the rollout / window-mean <m^2> of the microscopic reference of the SAME size
              (dxi.quant 'm2w' = mean over record phases of the window-mean phase curve; dxi.errs 'm2_ratio')
  E_m2_phase  phase-curve error = mean over record phases of |ln <m^2>_model(phase) - ln <m^2>_ref(phase)|
              (dxi.errs 'E_m2', natural logarithm; the paper's phase-curve error)
  r           loop-area error A_model / A_ref - 1 (reported, not used by the decision rule)
Chain bootstrap (conditional on the trained network): dxi.Run's stratified chain resampling (3 initial-state strata),
nboot and boot_label of the E3 cfg, key (role, P, L) for a rollout and ('small', P, L) for the reference - the keys the
frozen scorer uses, so the reference replicates are those of E3's own score. Intervals as dxi.err_ci (point +- 1.96 SD
for errors and ratios; percentile for the window-mean m2 itself).
Seed level: mean over the six model seeds and the two-sided 95% t interval with df = n - 1 (crs_post.t_interval).
Decision rule: per (L, P) cell of the cut-rep arm,
  outcome (i)  <=>  seed-mean m2_ratio > 1.2  AND  the seed-level t interval of m2_ratio excludes 1.
Equilibrium (descriptive): <m^2> ratio and U4 difference against the microscopic reference of the same size and T.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crs_small as cs  # noqa: E402  (imports the frozen crs_dxi / dxi)
import numpy as np  # noqa: E402
from h2hlib.score import strat_resample  # noqa: E402
from h2hlib.sim import seed_of  # noqa: E402

sys.path.insert(0, str(cs.CRS))
import crs_post  # noqa: E402  (frozen E3 post: t_interval)

dxi = cs.dxi
_f = dxi._f


def unit(R, qt, bt, cfg):
    """dxi metrics of one rollout Run against the reference (point quant qt, replicate quant bt)."""
    pt, bs = dxi.errs(dxi.quant(R, R.w0), qt), dxi.errs(dxi.quant(R, R.w), bt)
    o = dxi.err_ci(pt, bs, cfg['thresholds']['min_defined_frac'])
    return dict(m2_ratio=o['m2_ratio'], E_m2_phase=o['E_m2'], r=o['r'], m2w=o['m2w'], chains=R.B)


def decide(t, rule):
    """The pre-fixed rule on a seed-level summary of m2_ratio (t = crs_post.t_interval dict)."""
    if t.get('ci95') is None or t['df'] != rule['df']:
        return dict(outcome_i=None, reason=f"needs {rule['df'] + 1} seeds (have df = {t.get('df')})")
    ex = bool(t['ci95'][0] > 1 or t['ci95'][1] < 1); gt = bool(t['mean'] > rule['ratio_gt'])
    return dict(outcome_i=bool(ex and gt), mean_gt_threshold=gt, interval_excludes_1=ex)


def eq_stats(c, key, nboot, label):
    """Per temperature: <m^2>, U4 (chain-pooled moments) with stratified chain-bootstrap replicates."""
    m2, m4 = np.asarray(c['m2'], float), np.asarray(c['m4'], float); B = m2.shape[1]; o = []
    for i in range(m2.shape[0]):
        rs = np.random.RandomState(seed_of(label, *key, i) % 2 ** 32); J = np.stack([strat_resample(rs, B) for _ in range(nboot)])
        a, b = m2[i][J].mean(1), m4[i][J].mean(1)
        o.append(dict(m2=(m2[i].mean(), a), U4=(1 - m4[i].mean() / (3 * m2[i].mean() ** 2), 1 - b / (3 * a ** 2)), half=float(c['half'][i])))
    return o


def stage_score(a):
    d, cfg = cs.load_design(); out = Path(a.out).resolve(); ref = cs.reference_check(d, cfg); rule = d['decision']
    eff = json.loads((out / 'run_effective.json').read_text())
    exp = {(f'eq/{j[3:]}.npz' if j.startswith('eq_') else f'pred/{j}.npz') for j in eff['jobs']}   # the files this OUT was started for (a smoke run: a subset)

    def present(rel):
        if rel in exp and not (out / rel).exists():
            res['missing'].append(rel)
        return rel in exp and (out / rel).exists()
    res = dict(study=d['name'], plan=d['plan'], base=d['base'], smoke=bool(eff.get('smoke')), decision_rule=dict(rule, text='per (L, P) of cut-rep: outcome (i) iff seed-mean m2_ratio > 1.2 and the seed-level 95% t interval (df 5) excludes 1'),
               metric_note='m2_ratio = window-mean <m2> / reference window-mean <m2> (same L, microscopic); E_m2_phase = mean over record phases of |ln <m2>_model - ln <m2>_ref| on the window-mean phase curves (dxi.errs E_m2)',
               drive={}, eq={}, missing=[])
    for L in d['sizes']:
        for P in d['periods']:
            p = dxi.proto_of(cfg, P); units = {}; chains = None
            for arm in d['arms']:
                for s in d['seeds']:
                    role = cs.role_of(cfg, arm, s); rel = f'pred/{role}_P{P}_L{L}.npz'
                    if not present(rel):
                        continue
                    z = dict(np.load(out / rel)); m = json.loads(str(z['meta']))
                    if m['protocol'] != p or m['arm'] != arm or m['seed'] != s or m['net_sha256'] != cfg['kernels'][role]['sha256'] or m['burn'] != cfg['burn'] or m['L'] != L \
                            or (not eff.get('smoke') and (m['smoke'] or m['chains'] != d['chains'])):
                        raise RuntimeError(f'{rel}: meta differs from the design')
                    if chains is None:
                        RT = dxi.Run(dict(np.load(ref[(P, L)])), p, L, ('small', P, L), cfg); qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w)
                    chains = m['chains']; R = dxi.Run(z, p, L, (role, P, L), cfg)
                    units[f'{arm}_s{s}'] = dict(arm=arm, seed=s, role=role, **unit(R, qt, bt, cfg), stationarity=dxi.stationarity(R, cfg, (role, P, L)))
            if not units:
                continue
            cell = dict(protocol=p, reference=dict(file=str(ref[(P, L)].relative_to(cs.NEXT)), chains=RT.B, m2w=dxi.ci(qt['m2w'][0], bt['m2w']),
                                                   stationarity=dxi.stationarity(RT, cfg, ('small', P, L))), units=units, seed_level={}, decision={})
            for arm in d['arms']:
                us = [units[f'{arm}_s{s}'] for s in d['seeds'] if f'{arm}_s{s}' in units]
                if us:
                    cell['seed_level'][arm] = dict(seeds=[u['seed'] for u in us], **{k: crs_post.t_interval([u[k]['point'] for u in us]) for k in ('m2_ratio', 'E_m2_phase', 'r', 'm2w')},
                                                   m2_ratio_values=[u['m2_ratio']['point'] for u in us])
                    cell['decision'][arm] = decide(cell['seed_level'][arm]['m2_ratio'], rule)
            both = [s for s in d['seeds'] if all(f'{x}_s{s}' in units for x in ('cut-rep', 'intact'))]
            if both:   # descriptive: same network, the two sampling rules
                cell['seed_level']['cut-rep_minus_intact'] = dict(seeds=both, **{k: crs_post.t_interval([units[f'cut-rep_s{s}'][k]['point'] - units[f'intact_s{s}'][k]['point'] for s in both])
                                                                               for k in ('m2_ratio', 'E_m2_phase')})
            res['drive'][f'L{L}_P{P}'] = cell
    nb = cfg['nboot']
    for L in d['sizes']:
        if not present(f'eq/ref_L{L}.npz'):
            continue
        zr = dict(np.load(out / f'eq/ref_L{L}.npz')); mr = json.loads(str(zr['meta'])); SR = eq_stats(zr, ('ref', L), nb, d['boot_label_eq']); units = {}
        for arm in d['arms']:
            for s in d['seeds']:
                role = cs.role_of(cfg, arm, s); rel = f'eq/{role}_L{L}.npz'
                if not present(rel):
                    continue
                z = dict(np.load(out / rel)); m = json.loads(str(z['meta']))
                if any(m[k] != mr[k] for k in ('T', 'burn', 'nrec', 'chains')) or m['net_sha256'] != cfg['kernels'][role]['sha256']:
                    raise RuntimeError(f'{rel}: meta differs from the equilibrium reference / design')
                S = eq_stats(z, (role, L), nb, d['boot_label_eq'])
                units[f'{arm}_s{s}'] = dict(arm=arm, seed=s, T={str(T): dict(m2=dxi.ci(x['m2'][0], x['m2'][1]), U4=dxi.ci(x['U4'][0], x['U4'][1]), half_drift=x['half'],
                                                                         m2_ratio=dxi.ci(x['m2'][0] / y['m2'][0], x['m2'][1] / y['m2'][1], 'pc'),
                                                                         U4_diff=dxi.ci(x['U4'][0] - y['U4'][0], x['U4'][1] - y['U4'][1], 'pc'))
                                                                 for T, x, y in zip(mr['T'], S, SR)})
        cell = dict(T=mr['T'], chains=mr['chains'], burn=mr['burn'], nrec=mr['nrec'],
                    reference={str(T): dict(m2=dxi.ci(y['m2'][0], y['m2'][1]), U4=dxi.ci(y['U4'][0], y['U4'][1]), half_drift=y['half']) for T, y in zip(mr['T'], SR)}, units=units, seed_level={})
        for arm in d['arms']:
            us = [units[f'{arm}_s{s}'] for s in d['seeds'] if f'{arm}_s{s}' in units]
            if us:
                cell['seed_level'][arm] = {str(T): dict(seeds=[u['seed'] for u in us], **{k: crs_post.t_interval([u['T'][str(T)][k]['point'] for u in us]) for k in ('m2_ratio', 'U4_diff', 'm2', 'U4')}) for T in mr['T']}
        res['eq'][f'L{L}'] = cell
    if res['missing'] and not a.partial:
        raise RuntimeError(f"{len(res['missing'])} result files missing (first: {res['missing'][:3]}); use --partial for an incomplete / smoke OUT")
    res['n_expected_files'] = len(exp)
    cells = [c['decision'].get('cut-rep', {}).get('outcome_i') for c in res['drive'].values()]
    full = len(res['drive']) == len(d['sizes']) * len(d['periods']) and all(x is not None for x in cells) and not res['smoke']
    res['summary'] = dict(complete=bool(full), cut_rep_cells_outcome_i={k: c['decision'].get('cut-rep', {}).get('outcome_i') for k, c in res['drive'].items()},
                          overall=None if not full else '(i) at every size and period' if all(cells) else 'outcome (i) at no size or period: values reported; the design fixes no equivalence margin, so (ii) is not declared by a rule'
                          if not any(cells) else 'intermediate: report the values per size and period')
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=_f)); (out / 'score.md').write_text(report(res)); print(report(res)); return 0


def _c(c, d=3):
    if not c or c.get('point') is None:
        return 'n/a'
    return f"{c['point']:.{d}f}" + (f" [{c['ci95'][0]:.{d}f}, {c['ci95'][1]:.{d}f}]" if c.get('ci95') else '')


def _t(t, d=3):
    if not t or t.get('mean') is None:
        return 'n/a'
    return f"{t['mean']:.{d}f}" + (f" [{t['ci95'][0]:.{d}f}, {t['ci95'][1]:.{d}f}]" if t.get('ci95') else f" (n = {t['df'] + 1}, no interval)")


def report(res):
    o = [f"# EXP-2 colour_resample_small: score{' (SMOKE RUN: not a result)' if res['smoke'] else ''}", '', res['metric_note'], '', 'Decision rule: ' + res['decision_rule']['text'], '',
         '## Driven: seed level (mean [95% t interval])', '', '| L | P | arm | seeds | m2 ratio | E_m2_phase | outcome (i) |', '|---|---|---|---|---|---|---|']
    for k, c in res['drive'].items():
        L, P = k.split('_')
        for arm, s in c['seed_level'].items():
            dec = c['decision'].get(arm, {}).get('outcome_i') if arm == 'cut-rep' else ''
            o.append(f"| {L[1:]} | {P[1:]} | {arm} | {len(s['seeds'])} | {_t(s['m2_ratio'])} | {_t(s['E_m2_phase'])} | {dec} |")
    o += ['', '## Driven: per unit (point [95% chain-bootstrap interval])', '', '| L | P | arm | seed | chains | window m2 | m2 ratio | E_m2_phase | r | stationary |', '|---|---|---|---|---|---|---|---|---|---|']
    for k, c in res['drive'].items():
        L, P = k.split('_'); o.append(f"| {L[1:]} | {P[1:]} | reference | | {c['reference']['chains']} | {_c(c['reference']['m2w'], 4)} | | | | {c['reference']['stationarity']['passed']} |")
        for u in c['units'].values():
            o.append(f"| {L[1:]} | {P[1:]} | {u['arm']} | {u['seed']} | {u['chains']} | {_c(u['m2w'], 4)} | {_c(u['m2_ratio'])} | {_c(u['E_m2_phase'])} | {_c(u['r'])} | {u['stationarity']['passed']} |")
    o += ['', '## Equilibrium (descriptive)', '', '| L | T | arm | seed | <m2> | m2 ratio | U4 | U4 - U4_ref |', '|---|---|---|---|---|---|---|---|']
    for k, c in res['eq'].items():
        for T in c['T']:
            y = c['reference'][str(T)]; o.append(f"| {k[1:]} | {T} | reference | | {_c(y['m2'], 4)} | | {_c(y['U4'])} | |")
            for u in c['units'].values():
                x = u['T'][str(T)]; o.append(f"| {k[1:]} | {T} | {u['arm']} | {u['seed']} | {_c(x['m2'], 4)} | {_c(x['m2_ratio'])} | {_c(x['U4'])} | {_c(x['U4_diff'])} |")
            for arm, s in c['seed_level'].items():
                o.append(f"| {k[1:]} | {T} | {arm} | seed mean | {_t(s[str(T)]['m2'], 4)} | {_t(s[str(T)]['m2_ratio'])} | {_t(s[str(T)]['U4'])} | {_t(s[str(T)]['U4_diff'])} |")
    o += ['', f"Summary: {json.dumps(res['summary'])}", f"Missing files: {len(res['missing'])}"]
    return '\n'.join(o) + '\n'


def stage_anchor(a):
    """Original rule, this runner's code path (CPU, B chains) against the EXISTING original-rule rollout of the same net,
    protocol and RNG label structure (N15 Lscan_16_24 emu_s1 P200 L16; 1,320 chains, A6000). Two independent samples of
    the same process: z = difference / sqrt(SE_a^2 + SE_b^2) with chain-bootstrap SEs."""
    out = Path(a.out).resolve(); cfg = json.loads((cs.N15 / 'cfg_effective.json').read_text()); role, P, L = 'emu_s1', 200, 16; p = dxi.proto_of(cfg, P)
    fs = sorted((out / 'anchor').glob(f'{role}_P{P}_L{L}_B*.npz'))
    if not fs:
        raise RuntimeError('no anchor rollout (crs_small.py anchor first)')
    EX = dxi.Run(dict(np.load(cs.N15 / f'pred/{role}_P{P}_L{L}.npz')), p, L, (role, P, L), cfg); qe, be = dxi.quant(EX, EX.w0), dxi.quant(EX, EX.w)
    MT = dxi.Run(dict(np.load(cs.N15 / f'truth/truth_P{P}_L{L}.npz')), p, L, ('truth', P, L), cfg); qm, bm = dxi.quant(MT, MT.w0), dxi.quant(MT, MT.w)
    res = dict(existing=dict(file=str((cs.N15 / f'pred/{role}_P{P}_L{L}.npz').relative_to(cs.NEXT)), chains=EX.B, m2w=dxi.ci(qe['m2w'][0], be['m2w']),
                             m2_ratio_vs_micro=dxi.ci((qe['m2w'] / qm['m2w'])[0], be['m2w'] / bm['m2w'], 'pc')), runs=[])
    for f in fs:
        R = dxi.Run(dict(np.load(f)), p, L, ('anchor', P, L, f.name), cfg); q, b = dxi.quant(R, R.w0), dxi.quant(R, R.w)
        d = float(q['m2w'][0] - qe['m2w'][0]); se = math.hypot(float(b['m2w'].std(ddof=1)), float(be['m2w'].std(ddof=1)))
        ph = q['m2'][:, 0] - qe['m2'][:, 0]; sph = np.sqrt(b['m2'].std(1, ddof=1) ** 2 + be['m2'].std(1, ddof=1) ** 2); zph = ph / sph
        E = float(np.abs(np.log(q['m2'][:, 0]) - np.log(qe['m2'][:, 0])).mean())
        Eb = np.abs(np.log(b['m2']) - np.log(be['m2'])).mean(0)
        res['runs'].append(dict(file=f.name, chains=R.B, m2w=dxi.ci(q['m2w'][0], b['m2w']), diff_m2w=d, se_diff=se, z_m2w=d / se,
                                ratio_m2w=float(q['m2w'][0] / qe['m2w'][0]), phase_z_rms=float(np.sqrt(np.mean(zph ** 2))), phase_z_absmax=float(np.abs(zph).max()),
                                n_phase=int(len(zph)), E_m2_phase_vs_existing=dxi.ci(E, Eb, 'pc'), within_sampling_error=bool(abs(d / se) < 2.5),
                                note='phase_z: per record phase, difference of the window-mean <m2> phase curves over its bootstrap SE (phases are correlated; rms ~ 1 expected)'))
    (out / 'anchor' / 'anchor.json').write_text(json.dumps(res, indent=1, default=_f))
    e = res['existing']; print(f"existing original-rule rollout {e['file']}: chains {e['chains']}, window-mean m2 {_c(e['m2w'], 4)}, ratio to the micro run {_c(e['m2_ratio_vs_micro'])}")
    for r in res['runs']:
        print(f"this runner, original rule, {r['file']}: chains {r['chains']}, window-mean m2 {_c(r['m2w'], 4)}; difference {r['diff_m2w']:+.4f} +- {r['se_diff']:.4f} (z = {r['z_m2w']:+.2f}); "
              f"phase curve z rms {r['phase_z_rms']:.2f}, |z| max {r['phase_z_absmax']:.2f} over {r['n_phase']} phases; E_m2_phase between the two {_c(r['E_m2_phase_vs_existing'])}; "
              f"within sampling error: {r['within_sampling_error']}")
    return 0 if all(r['within_sampling_error'] for r in res['runs']) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('score', 'anchor')); ap.add_argument('--out', required=True); ap.add_argument('--partial', action='store_true')
    a = ap.parse_args(argv)
    return stage_score(a) if a.cmd == 'score' else stage_anchor(a)


if __name__ == '__main__':
    sys.exit(main())
