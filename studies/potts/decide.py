"""Pre-registered decision rules (PREREGISTRATION_DRAFT.md sec. 6) applied to the two score.json files.
Usage: python decide.py eq OUT_eq   |   python decide.py proto OUT_proto
Fixed denominators: a unit whose statistic is missing counts as NOT favourable (never dropped).

Fail-closed (Audit N4-01): no directional token is issued unless the CURRENT state verifies - LOCK.json (h2hlib.lock.verify,
including the truth checks), the truth manifest, and SCORE_BINDING.json (score.json / lock / truth manifest / config /
scorer+decision code hashes). Otherwise every statistic is INTEGRITY_UNVERIFIED with the reasons.
Support gate (Audit N4-07): the insufficient_support rule uses the number of FINITE GP-FSS predictions (m2 and U4) on the
common region (pre-lock GP status != outside_support, truth not nonstationary), recomputed here from the LOCKED
gpfss_points.npz and the scorer's truth statuses and cross-checked against score.json's support block; < 5 ->
insufficient_support (no advantage either way). The frozen scorer's failure penalty is unchanged and still reported.
The two tasks are decided and reported SEPARATELY; there is no combined 'generality' token.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

INSUFFICIENT = ('At L={L} GP-FSS predicted fewer than five points inside its pre-specified support, so the L={L} head-to-head '
                'comparison does not stand; L={L} results are reported as the emulator full-grid error against the reference only, '
                'and no extrapolation advantage or disadvantage is claimed.')
UNVERIFIED = 'INTEGRITY_UNVERIFIED'


def _unverified(keys, problems):
    r = {k: dict(status=UNVERIFIED, problems=problems) for k in keys}
    r['integrity'] = dict(ok=False, problems=problems); return r


def eq(out, units=None, min_support=5):
    import potts_eq as EQ
    from h2hlib import lock
    out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text()); Ls = cfg['targets']['sizes']
    keys = [f'{s}_L{L}' for L in Ls for s in ('E_m2', 'E_U4')]
    ok, prob = EQ.verify_binding(out)
    if not ok:
        return _unverified(keys, prob)
    s = json.loads((out / 'score.json').read_text())
    gp = lock.Locked(out / 'LOCK.json', out).npz('pred/gpfss_points.npz')
    sup = EQ.support_block(gp, {k: v['truth_status'] for k, v in s['per_T'].items()}, Ls, min_support)
    if sup != s.get('support'):
        return _unverified(keys, ['support block in score.json differs from the recomputation from locked predictions'])
    res = {}; units = tuple(n for n in cfg['methods']) if units is None else units; ref = cfg['score_ref']
    for L in Ls:
        sp = sup[f'L{L}']
        for stat in ('E_m2', 'E_U4'):
            k = f'{stat}_L{L}'; d = s['deltas_vs_ref'].get('gpfss', {}).get(k)          # E_gpfss - E_ref = Delta_HH
            counts = dict(support=sp, gpfss_n_fail=(s['summary'].get('gpfss', {}).get(f'n_fail_L{L}') or {}).get('point'),
                          truth_stationarity=s['truth_stationarity'].get(f'L{L}'), truth_procedure=s.get('truth_procedure', {}).get(str(L)))
            if sp['status'] != 'ok' or d is None or d.get('n_cells', 0) < min_support or d.get('delta') is None:
                res[k] = dict(status='insufficient_support', sentence=INSUFFICIENT.format(L=L),
                              n_finite_gpfss_common=sp['n_finite_both'], counts=counts,
                              emulator_full_grid_error={u: (s['summary'].get(u, {}).get(k) or {}).get('point') for u in units}); continue
            vals = []
            for u in units:
                if u == ref:
                    vals.append(d['delta'])
                else:
                    c = s['pair_contrasts'].get(f'gpfss__vs__{u}', {}).get(k, {})
                    vals.append(c.get('delta') if c.get('n_common', 0) >= min_support else None)
            npos = sum(v is not None and v > 0 for v in vals); nneg = sum(v is not None and v < 0 for v in vals)
            lo, hi = d['ci95'] if d.get('ci95') else (None, None)
            if d['delta'] > 0 and npos == len(units):
                tok = 'EMULATOR_BETTER' + ('' if lo is not None and lo > 0 else ' (interval includes 0)')
            elif d['delta'] < 0 and nneg == len(units):
                tok = 'GPFSS_BETTER' + ('' if hi is not None and hi < 0 else ' (interval includes 0)')
            else:
                tok = 'NO_DIRECTIONAL_ADVANTAGE_ESTABLISHED'
            stop = None
            if stat == 'E_m2' and L == max(Ls):
                stop = 'fired' if d['method'] is not None and d['ref'] is not None and d['ref'] >= 2 * d['method'] else 'not fired'
            res[k] = dict(status=tok, headline_delta=d['delta'], ci95=d.get('ci95'), n_cells=d['n_cells'], units=dict(zip(units, vals)),
                          n_positive=npos, n_units=len(units), stop_rule_emu_ge_2x_gpfss=stop, primary=(k == f'E_m2_L{max(Ls)}'),
                          counts=counts)
    res['edge_flags_final'] = {n: json.loads((out / 'pred' / f'net_{n}.manifest.json').read_text())['edge_flags_final'] for n in cfg['methods']}
    res['edge_note'] = 'prefix "comparison at the training-budget limit" to the headline if any final edge flag is non-empty'
    res['integrity'] = dict(ok=True, lock_sha256=s['integrity']['lock_sha256'])
    res['stationarity_tolerance_note'] = ('U4 drift tolerance 0.02 = the same ABSOLUTE tolerance as the Ising I5 gate (Potts U4 range '
                                          '1/3..2/3 is half the Ising range); CIs and failed/unavailable cell counts are reported above')
    return res


def proto(out):
    import potts_eq as EQ
    import potts_proto as PP
    out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text()) if (out / 'cfg_effective.json').exists() else {}
    if cfg.get('periodic_primary_status') == PP.NOT_AVAILABLE_PRECAL:
        return dict(status='NOT_AVAILABLE', reason='periodic window calibration failed (pre-registered final failure rule)')
    ok, prob = EQ.verify_binding(out, code=PP.SCORER_CODE)
    if not ok:
        return dict(status=UNVERIFIED, problems=prob)
    s = json.loads((out / 'score.json').read_text()); pr = s.get('primary_result') or {}
    if pr.get('point') is None:
        return dict(status='NOT_AVAILABLE', reason=pr.get('status'), integrity=dict(ok=True, lock_sha256=s['lock_sha256']))
    lo, hi = pr['ci95']; dist = pr.get('distribution_over_units') or {}
    units = dist.get('units', []); nbetter = sum(u.get('delta') is not None and u['delta'] < 0 for u in units)
    tok = 'EMULATOR_BETTER' if hi is not None and hi < 0 and nbetter >= 2 else \
          'FSS_T_BETTER' if lo is not None and lo > 0 and sum(u.get('delta') is not None and u['delta'] > 0 for u in units) >= 2 else 'NO_ADVANTAGE_SHOWN'
    return dict(status=tok, point=pr['point'], ci95=[lo, hi], units_better=nbetter, n_units=len(units) or None,
                rule='EMULATOR_BETTER iff 95% upper < 0 and >= 2 of 3 model-seed units < 0 (I9 rule)', integrity=dict(ok=True, lock_sha256=s['lock_sha256']))


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


# ------------------------------------------------------------------------------------------------ final decision (R4-05)
def final_inputs(out, kind):
    """The inputs a final decision is bound to, from the CURRENT state; raises if the score binding does not verify
    (lock incl. truth checks, truth manifest, score.json <-> SCORE_BINDING <-> lock / truth manifest / cfg / scorer code)."""
    import potts_eq as EQ
    import potts_proto as PP
    from pottslib import guard as G_
    out = Path(out); code = PP.SCORER_CODE if kind == 'proto' else None
    ok, prob = EQ.verify_binding(out, code)
    if not ok:
        raise RuntimeError(f'{kind} decision: score binding does not verify: {prob}')
    b = json.loads((out / 'SCORE_BINDING.json').read_text())
    return dict(schema='potts_final_decision_binding_v1', kind=kind, score_sha256=G_.sha256(out / 'score.json'),
                score_binding_sha256=G_.sha256(out / 'SCORE_BINDING.json'), lock_sha256=b['lock_sha256'],
                truth_manifest_sha256=b['truth_manifest_sha256'], truth_manifest_file_sha256=G_.sha256(out / 'truth' / 'TRUTH_MANIFEST.json'),
                cfg_sha256=G_.sha256(out / 'cfg_effective.json'), scorer_sha256=EQ.scorer_code_sha(code),
                decide_sha256=G_.sha256(Path(__file__).resolve()))


def _decide(out, kind):
    r = eq(out) if kind == 'eq' else proto(out)
    if not (r.get('integrity') or {}).get('ok'):
        raise RuntimeError(f'{kind} decision: integrity not verified: {r.get("integrity") or r.get("problems")}')
    return r


def _rt(x):
    from pottslib import guard as G_
    return G_.canon(json.loads(json.dumps(x, default=G_._jdefault)))


def write_final(out, kind):
    """decision.json = the decision rule applied to the CURRENT verified score + final_binding (input hashes). A previous
    decision.json that no longer verifies is kept under work/superseded_decisions/ (never silently overwritten)."""
    import shutil
    import time
    from pottslib import guard as G_
    out = Path(out); inp = final_inputs(out, kind); r = _decide(out, kind); rec = dict(r, final_binding=inp); p = out / 'decision.json'
    if p.exists():
        ok, _ = check_final(out, kind)
        if ok:
            return json.loads(p.read_text())
        dest = out / 'work' / 'superseded_decisions'; dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest / f'decision.{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}.{time.time_ns()}.json')
    G_.check_fence(f'{kind} final decision')
    G_.atomic_write_json(p, rec); return rec


def check_final(out, kind):
    """READ-ONLY semantic check used as the runner completion test of eq:decide / proto:decide: decision.json exists, its
    final_binding equals the inputs recomputed from the current state (score / binding / lock / truth manifest / cfg /
    scorer + decision code), and its content equals the decision rule re-applied now. Returns (ok, problems)."""
    out = Path(out); p = out / 'decision.json'
    if not p.exists():
        return False, ['decision.json missing']
    try:
        rec = json.loads(p.read_text())
    except ValueError as e:
        return False, [f'decision.json unreadable: {e}']
    try:
        inp = final_inputs(out, kind); r = _decide(out, kind)
    except Exception as e:  # noqa: BLE001
        return False, [str(e)[:600]]
    prob = []
    if _rt(rec.get('final_binding')) != _rt(inp):
        fb = rec.get('final_binding') or {}
        prob.append('final_binding stale: ' + ', '.join(k for k in inp if _rt(fb.get(k)) != _rt(inp[k])))
    if _rt({k: v for k, v in rec.items() if k != 'final_binding'}) != _rt(r):
        prob.append('decision content differs from the rule re-applied to the current score')
    return not prob, prob


if __name__ == '__main__':
    r = eq(sys.argv[2]) if sys.argv[1] == 'eq' else proto(sys.argv[2])
    print(json.dumps(r, indent=1, default=_clean))
