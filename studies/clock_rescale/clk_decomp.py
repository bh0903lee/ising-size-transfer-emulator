#!/usr/bin/env python
"""E5 common-cohort decomposition (audit full_followups_20261201, M02). Post-processing only; clk.py (frozen, running) is
imported read-only and not changed.

    python -B clk_decomp.py --cfg cfg.json --out OUT --dest FILE.json [--boot]

Problem fixed: clk.reading takes raw = H2 - H1 and clocked = H2c - H1c from dstr.contrast, whose 'steady_state'
aggregate keeps the seeds whose units of THAT contrast are eligible. raw and clocked can therefore rest on different seed
sets, and share_removed = 1 - clocked / raw mixes the clock effect with the sample change (interaction uses a third set).

Here, per decomposition entry, period and metric, every role (raw, clocked, h1_clock, h2_clock, interaction) is computed
on ONE common seed set: the seeds for which all four units (H1, H2, H1c, H2c) exist and - reading 'steady_state' - are
all both-sides eligible (the unit 'eligible' flag score_P stored, i.e. dstr.unit_eligibility); reading 'all_units': all
four units exist. Per role: seed mean, seed-level t interval (dstr.t_interval), position vs 0, n, sign agreement, and the
bootstrap 'pc' interval of the seed mean exactly as dstr.contrast forms it (each seed's contrast replicates on the shared
reference replicates, averaged over the common seeds -> dxi.ci 'pc'), so the reference bootstrap pairing is kept.
share_removed = 1 - clocked_mean / raw_mean is given only when n >= 2, the raw seed-level t interval excludes 0 and the
clocked mean is defined; otherwise None with share_reason. The per-seed identity interaction = clocked - raw =
h2_clock - h1_clock is checked on the common set (identity_residual). The ratio is descriptive, not a test.

Inputs. Points and eligibility come from OUT/score.json (units[name][X]['point'], units[name]['eligible']; the same
values dstr.contrast summed). score.json does NOT contain the bootstrap replicates of the unit errors, so without --boot
the bootstrap interval is None (boot_note says so). --boot recomputes the replicate arrays from the locked predictions
and the truth exactly as dstr.score_P does (after lock.verify + truth manifest check bound to score.json) and asserts
that the recomputed points equal the stored ones.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clk  # noqa: E402  (frozen; read-only)
from clk import dstr, lock  # noqa: E402

EM = dstr.EM
ROLES = ('raw', 'clocked', 'h1_clock', 'h2_clock', 'interaction')
READINGS = clk.READINGS   # ('steady_state', 'all_units')


def terms_of(cfg):
    th = cfg['contrasts']
    return {cn: c['terms'] for f in ('primary', 'secondary', 'reused', 'e10', 'e6', 'matched', 'confirm', 'pairs') if f in th for cn, c in th[f].items()}


def _role(rep, terms, seeds, X):
    """Seed values of one linear contrast on `seeds`; returns the entry in clk.reading's field names."""
    pts = [sum(c * rep[f'{st}_s{s}'][X][0] for st, c in terms.items()) for s in seeds]
    P_ = np.array([np.nan if p is None else p for p in pts], float)
    has_b = bool(seeds) and all(rep[f'{st}_s{s}'][X][1] is not None for s in seeds for st in terms)
    boot = None
    if has_b:
        Bs = np.mean([sum(c * np.asarray(rep[f'{st}_s{s}'][X][1], float) for st, c in terms.items()) for s in seeds], 0)
        boot = dstr.ci(P_.mean(), Bs, 'pc')
    o = dict(mean=None, ci95=None, df=None, position=None, n_seeds=len(seeds), boot_ci95=boot and boot.get('ci95'),
             signs_agree=bool(np.all(P_ > 0) or np.all(P_ < 0)) if len(seeds) else None, per_seed=dict(zip(map(str, seeds), P_.tolist())))
    if not len(seeds):
        return o, P_
    if not np.all(np.isfinite(P_)):
        o['undefined'] = True; return o, P_
    t = dstr.t_interval(P_)
    if t['se'] is not None:   # as dstr.contrast: no seed_t below two seeds -> mean None in clk.reading
        st_ = dict(point=t['mean'], ci95=t['ci95'], df=t['df'])
        o.update(mean=st_['point'], ci95=st_['ci95'], df=st_['df'], position=clk._sign(st_))
    return o, P_


def decompose(cfg, rep, dc, seeds, X, rd):
    """One decomposition entry dc (role -> contrast name) at one period/metric on the common seed set."""
    T = terms_of(cfg); models = sorted({st for role in ROLES if role in dc for st in T[dc[role]]})
    common = [s for s in seeds if all(f'{m}_s{s}' in rep for m in models)
              and (rd == 'all_units' or all(rep[f'{m}_s{s}']['eligible'] for m in models))]
    q = dict(common_seeds=common, n=len(common), models=models); vals = {}
    for role in ROLES:
        if role in dc:
            q[role], vals[role] = _role(rep, T[dc[role]], common, X); q[role]['contrast'] = dc[role]
    raw, cl = q.get('raw', {}), q.get('clocked', {})
    if len(common) < 2:
        q['share_removed'], q['share_reason'] = None, f'n common seeds = {len(common)} < 2'
    elif raw.get('position') not in ('below 0', 'above 0'):
        q['share_removed'], q['share_reason'] = None, f"raw interval {raw.get('position') or 'undefined'}"
    elif cl.get('mean') is None:
        q['share_removed'], q['share_reason'] = None, 'clocked mean undefined'
    else:
        q['share_removed'], q['share_reason'] = float(1 - cl['mean'] / raw['mean']), None
    if len(common) and all(r in vals for r in ROLES):
        with np.errstate(invalid='ignore'):
            r1 = np.nanmax(np.abs(vals['interaction'] - (vals['clocked'] - vals['raw']))) if np.isfinite(vals['interaction']).any() else None
            r2 = np.nanmax(np.abs(vals['interaction'] - (vals['h2_clock'] - vals['h1_clock']))) if np.isfinite(vals['interaction']).any() else None
        q['identity_residual'] = dict(interaction_minus_clocked_plus_raw=None if r1 is None else float(r1),
                                      interaction_minus_h2clock_plus_h1clock=None if r2 is None else float(r2))
    return q


def decomposition(cfg, reps):
    """reps: {period string: rep} with rep[name] = {X: (point, boot replicates or None), 'eligible': bool}."""
    T = terms_of(cfg); o = {rd: {} for rd in READINGS}
    for rd in READINGS:
        for dn, dc in cfg.get('decomposition', {}).items():
            o[rd][dn] = {}
            models = sorted({st for role in ROLES if role in dc for st in T[dc[role]]}); seeds = dstr.common_seeds(cfg, models)
            for Ps, rep in reps.items():
                for X in cfg['contrasts']['metrics']:
                    o[rd][dn][f'P{Ps}|{X}'] = decompose(cfg, rep, dc, seeds, X, rd)
    return o


def rep_from_score(res, metrics):
    """Points and eligibility from score.json (no bootstrap replicates are stored there)."""
    reps = {}
    for Ps, rp in res['P'].items():
        reps[Ps] = {n: dict({X: ((u.get(X) or {}).get('point'), None) for X in metrics}, eligible=bool(u.get('eligible'))) for n, u in rp['units'].items()}
    return reps


def rep_with_boot(cfg, out, res, reps):
    """Recompute the unit error replicates as dstr.score_P does (same Run/quant/errs, same RNG labels) from the locked
    predictions and the truth; assert the points equal score.json's."""
    out = Path(out); v = lock.verify(out / 'LOCK.json', out); tm = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tm['ok'] or res['binding']['lock_sha256'] != v['lock_sha256'] or res['binding']['truth_manifest_sha256'] != tm['manifest_sha256']:
        raise RuntimeError('lock / truth manifest not ok or not bound to score.json')
    Lk = lock.Locked(out / 'LOCK.json', out); L = cfg['L']; T = terms_of(cfg)
    need = {st for dc in cfg.get('decomposition', {}).values() for role in ROLES if role in dc for st in T[dc[role]]}
    for Ps, rep in reps.items():
        P = int(Ps); p = dstr.proto_of(cfg, P)
        dT = dict(np.load(out / f'truth/truth_P{P}_L{L}.npz')); RT = dstr.Run(dT, p, L, ('truth', P, L), cfg); qt, bt = dstr.quant(RT, RT.w0), dstr.quant(RT, RT.w)
        for name, st, seed, ex in dstr.eval_models(cfg, out):
            if st not in need or name not in rep:
                continue
            d = Lk.npz(f'pred/{name}_P{P}_L{L}.npz'); R = dstr.Run(d, p, L, (name, P, L), cfg); q, b = dstr.quant(R, R.w0), dstr.quant(R, R.w)
            pt, bs = dstr.errs(q, qt), dstr.errs(b, bt)
            new = {'abs_r': (abs(pt['r'][0]), np.abs(bs['r'])), EM: (pt['E_m2'][0], bs['E_m2'])}
            for X in cfg['contrasts']['metrics']:
                old = rep[name][X][0]; a = dstr._fnum(new[X][0])
                if not ((old is None and a is None) or (old is not None and a is not None and abs(old - a) <= 1e-12 * max(1., abs(old)))):
                    raise RuntimeError(f'{name} P{P} {X}: recomputed point {a} != score.json {old}')
                rep[name][X] = (rep[name][X][0], new[X][1])
            del d, R
    return reps


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--dest', required=True); ap.add_argument('--boot', action='store_true')
    a = ap.parse_args(argv); out = Path(a.out).resolve(); cfg = json.loads(Path(a.cfg).read_text())
    if not (out / 'DONE').exists() or (out / 'FAILED').exists():
        raise SystemExit(f'{out}: needs DONE and no FAILED (see DONE_FAILED_CHECK.md)')
    if json.loads((out / 'cfg_effective.json').read_text()) != cfg:
        raise SystemExit('--cfg differs from OUT/cfg_effective.json')
    res = json.loads((out / 'score.json').read_text()); reps = rep_from_score(res, cfg['contrasts']['metrics'])
    if a.boot:
        reps = rep_with_boot(cfg, out, res, reps)
    o = dict(schema='e5_clk_decomp_v1', audit='full_followups_20261201 M02', score_sha256=lock.sha256(out / 'score.json'),
             lock_sha256=res['binding']['lock_sha256'], truth_manifest_sha256=res['binding']['truth_manifest_sha256'],
             clk_decomp_sha256=lock.sha256(Path(__file__)), clk_sha256=lock.sha256(HERE / 'clk.py'), boot=bool(a.boot),
             boot_note=None if a.boot else 'score.json stores no bootstrap replicates; run with --boot for the bootstrap intervals',
             note='common-cohort decomposition: every role on the seeds whose four units exist (and are all eligible, steady_state); '
                  'share_removed descriptive only. clk.reading in score.json is the per-contrast table (different seed sets).',
             reading=decomposition(cfg, reps))
    dest = Path(a.dest)
    with open(dest, 'x') as f:   # never overwrite a result
        json.dump(o, f, indent=1)
    print('wrote', dest); return 0


if __name__ == '__main__':
    sys.exit(main())
