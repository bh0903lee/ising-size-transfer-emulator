"""backbone_nn_c12 summary (read-only, CPU): SUMMARY.md / SUMMARY.json from the two score files and nc_post.json.

  python -B nc_summary.py [--out OUT_nc1 OUT_nc2] [--write DIR]

Fixed denominator: 6 units = 2 data sets (NN data sets 1, 2; JSON keys keep the code name 'contract') x model seeds 1, 2, 3
of the MPNN (per data set: 3). Fixed grid (Audit B2): per data set the planned protocol_L keys of the protocol run (10)
x the planned units (3) = 30 rows, 60 in all (asserted). A unit with a VERIFIED training-failure marker (bound to its
build identity, PLAN.md 7.2) stays in the denominator with no values; any other planned unit must have score_i9.json and
nc_post.json in its base (OUT/i9, or OUT/subsets/<family>/i9 when a unit failed), else the files are listed in
'missing'. A post result counts only if its provenance matches the score file (sha256), the code gate is the freeze
record and nboot equals the config's nboot_i9; otherwise it is listed in 'problems' and not used (audit M3).
No pass / fail rule: values, intervals, signs and counts only (PLAN.md section 8).
Per row (data set, protocol_L, unit):
  E_m2_full_record   score summary E_m2 of the unit (point, bootstrap SE) and of the same-seed emulator unit
  D_E_emu, D_E_fss   nc_post paired contrasts E_m2(unit) - E_m2(emulator same seed) / - E_m2(fss_t) (point, 95 % interval)
  periodic only: r and interval, unit / emulator / reference stationarity, class (steady_state / finite_window),
  E_m2_phase (point, interval, noise floor) and window, D_r_emu, D_r_fss (nc_post).
  D_r_emu (Audit B1, audit m8): on the primary protocol_L only (the protocol run's primary, hyst L = 128) the frozen
  score's official primary as nc_post copied it (loop_area.official_primaries; a missing official value stays missing,
  with its status); on every other periodic protocol (hystslow) nc_post's value on that protocol's own window.
Also (PLAN.md sections 3, 8; audit M1, m6):
  verdict_agreement  per data set and periodic protocol: the reference test and every existing method's stationarity
                     verdict (True / False / None = not tested) of OUR score versus the existing
                     protocol/REP_OUT_s<k>/score.json (our verdicts are the ones used; disagreements are listed)
  seed_stats         per data set and protocol: mean and sample SD (ddof = 1) over model seeds of E_m2_full_record (E^log)
                     of the MPNN and of the same-seed emulator units, and of |r| on periodic protocols where defined
                     (n given; SD None when n < 2); the manuscript's Table 2 format
  contract0_n3       the same values for N3 on NN data set 0 (ml_baselines/MAIN_OUT/i9/score_i9.json, read-only), for Q3
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
N_PLANNED = 6
N3_SCORE = NEXT / 'ml_baselines' / 'MAIN_OUT' / 'i9' / 'score_i9.json'
EXISTING = ('emu', 'emu_s2', 'emu_s3', 'm3', 'm3c4', 'relax', 'fss_t')
POST_SCHEMA = 'nc12_post_v1'
ROWS_PER_TASK = 30   # production: 10 protocol_L keys x 3 model seeds


def mean_sd(v):
    v = [float(x) for x in v if x is not None]
    return dict(n=len(v), mean=statistics.fmean(v) if v else None, sd=statistics.stdev(v) if len(v) > 1 else None)


def ext_run(cfg):
    p = Path(cfg['i9_run']); return p if p.is_absolute() else (NEXT / 'ml_baselines' / p).resolve()


def verdicts(sc, ext, score_file=None):
    """Our score's periodic-stationarity verdicts vs the existing score of the same protocol run (audit M1). Verdicts are
    compared as recorded: True, False or None (not tested, e.g. the reference failed so no method was tested)."""
    f = ext / 'score.json'
    if not f.exists():
        return dict(existing_score=str(f), status='existing score.json missing', n_compared=0, disagreements=[])
    old = json.loads(f.read_text())['protocols']; dis = []; n = 0
    for key, e in sorted(sc['protocols'].items()):
        c1, c0 = e.get('cycles') or {}, (old.get(key) or {}).get('cycles') or {}
        if not c1 or not c0:
            continue
        pairs = [('reference', _g(c1, 'truth_test', 'passed'), _g(c0, 'truth_test', 'passed'))]
        pairs += [(m, _g(c1, 'methods', m, 'stationary_test', 'passed'), _g(c0, 'methods', m, 'stationary_test', 'passed')) for m in EXISTING if m in (c0.get('methods') or {})]
        for m, a, b in pairs:
            n += 1
            if _tri(a) != _tri(b):
                dis.append(dict(protocol=key, method=m, ours=_tri(a), existing=_tri(b)))
    return dict(score_file=score_file, existing_score=str(f), existing_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), n_compared=n, disagreements=dis,
                rule='our score_i9.json verdicts are used for every r / D_r row and class (PLAN.md section 3); listed disagreements are reported with both verdicts')


def _tri(x):
    return None if x is None else bool(x)


def _g(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def emu_of(j):
    return 'emu' if int(j) == 1 else f'emu_s{int(j)}'


def plan_keys(cfg, ic):
    """The planned protocol_L keys of one task, in the protocol run's order: its protocols x sizes (proto.sizes_of), as the
    frozen mlb and nc_post iterate them (i9_protocols / i9_eval_override exist in smoke configs only)."""
    ev = dict(ic['eval'], **(cfg.get('i9_eval_override') or {})); sel = cfg.get('i9_protocols')
    return {f"{p['name']}_L{L}": p for p in ic['protocols'] if not sel or p['name'] in sel for L in p.get('sizes', ev['sizes'])}


def failure_markers(cfg, out, k, units):
    """(verified, unverified) training-failure markers. A marker counts only if it is bound to the unit's build identity
    (j2_mlb.training_failed, the rule the lock / score subsets use); an unverified marker is reported, never counted."""
    pred = out / f's{k}' / 'pred'
    have = sorted(u for u in units if (pred / f'{u}_TRAINING_FAILED.json').exists())
    if not have:
        return [], []
    sys.path.insert(0, str(NEXT / 'backbone_j2_potts'))
    import bjplib
    bjplib.use_mlb()
    import j2_mlb
    import mlb
    ok = [u for u in have if j2_mlb.training_failed(mlb, cfg, out, k, u)]
    return ok, [u for u in have if u not in ok]


def post_problems(post, score_path, cfg, smoke):
    """Audit M3: a post result counts only if it was computed from THIS score file (sha256), under the frozen code gate,
    with the configured number of bootstrap replicates."""
    pv = post.get('provenance') or {}; bad = []
    if post.get('schema') != POST_SCHEMA:
        bad.append(f'post schema {post.get("schema")!r}')
    if (pv.get('inputs') or {}).get('score_sha256') != hashlib.sha256(Path(score_path).read_bytes()).hexdigest():
        bad.append('post provenance score_sha256 != sha256(score_i9.json)')
    if not isinstance(post.get('code_gate'), dict) and not smoke:
        bad.append(f'post code_gate is not the freeze record ({post.get("code_gate")!r})')
    if pv.get('nboot') != int(cfg.get('nboot_i9', 1000)):
        bad.append(f'post nboot {pv.get("nboot")} != cfg nboot_i9 {cfg.get("nboot_i9", 1000)}')
    return bad


def load(out, post_name='nc_post.json'):
    """Rows of one task on its FIXED grid (planned protocol_L keys x planned units; production: 10 x 3 = 30). Values come
    from the score and post result of the base that holds the unit (OUT/i9, or OUT/subsets/<family>/i9 when a unit failed,
    PLAN.md 7.2). Every planned unit without a verified failure marker must have both files there, else it is listed in
    'missing'; nothing is filled in."""
    out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text()); k = int(cfg['i9_contract_seed'])
    smoke = bool((cfg.get('nc') or {}).get('smoke'))
    units = {f'{f}_s{j}': (f, int(j)) for f in sorted(cfg['families']) for j in cfg['model_seeds']}
    failed, unverified = failure_markers(cfg, out, k, units)
    ext = ext_run(cfg); ic = json.loads((ext / 'cfg_effective.json').read_text())
    plan = plan_keys(cfg, ic)
    if not smoke:
        assert len(plan) == 10 and len(units) == 3, (out, len(plan), len(units))
    pk = f"{_g(ic, 'primary', 'protocol')}_L{_g(ic, 'primary', 'L')}"
    base_of = {u: (out / 'subsets' / f / 'i9' if failed else out / 'i9') for u, (f, _) in units.items()}
    bases = [out / 'i9'] + sorted(out.glob('subsets/*/i9'))           # Audit B2: the i9 folders themselves
    scores, posts, missing, problems = {}, {}, [], []
    for b in bases:
        if (b / 'score_i9.json').exists():
            scores[b] = json.loads((b / 'score_i9.json').read_text())
            if sorted(scores[b]['protocols']) != sorted(plan):
                problems.append(f'{b / "score_i9.json"}: protocol keys {sorted(scores[b]["protocols"])} != planned {sorted(plan)}')
        if (b / post_name).exists():
            q = json.loads((b / post_name).read_text())
            if b in scores:
                bad = post_problems(q, b / 'score_i9.json', cfg, smoke)
                if bad:
                    problems += [f'{b / post_name}: {x}' for x in bad]; continue   # not used
            posts[b] = q
    need = sorted({base_of[u] for u in units if u not in failed})
    for b in need:
        for f, have in (('score_i9.json', b in scores), (post_name, b in posts)):
            if not have:
                missing.append(str(b / f))
    if not need:   # every unit failed (verified): nc_post records that explicitly in OUT/i9
        st = posts.get(out / 'i9', {}).get('status')
        if st != 'all units training failed':
            missing.append(f'{out / "i9" / post_name} (status "all units training failed")')
    any_sc = next(iter(scores.values()), None); any_b = next(iter(scores), None)
    rows = []
    for key, p in plan.items():
        periodic = p.get('kind') == 'periodic'
        for u, (f, j) in units.items():
            b = base_of[u]; sc = scores.get(b) if u not in failed else None; po = posts.get(b) if u not in failed else None
            e = _g(sc, 'protocols', key) or {}; pe = _g(po, 'protocols', key) or {}; ph = _g(po, 'phase', 'protocols', key) or {}
            e0 = _g(any_sc, 'protocols', key) or {}                       # comparators: the same in every score of the task
            em = emu_of(j)
            status = ('training failed (verified marker)' if u in failed else 'score missing' if sc is None else 'post missing' if po is None
                      else 'unit not in score' if _g(e, 'summary', u) is None else 'ok')
            r = dict(contract=k, protocol=key, unit=u, seed=j, emulator_unit=em, training_failed=u in failed, status=status,
                     E_m2_full_record=_g(e, 'summary', u, 'E_m2'), E_m2_full_record_emulator=_g(e0, 'summary', em, 'E_m2'),
                     E_m2_full_record_fss_t=_g(e0, 'summary', 'fss_t', 'E_m2'),
                     D_E_emu=_g(pe, 'e_m2', 'units', u, 'D_E_emu'), D_E_fss=_g(pe, 'e_m2', 'units', u, 'D_E_fss'))
            if periodic:
                cyc = e.get('cycles') or {}; cyc0 = e0.get('cycles') or {}
                m = _g(cyc, 'methods', u) or {}; me = _g(cyc0, 'methods', em) or {}; pm = _g(ph, 'methods', u) or {}
                post_r = _g(pe, 'loop_area', 'units', u, 'D_r_emu')
                if key == pk:
                    # Audit B1 / audit m8: ONLY on the primary protocol_L the official D_r_emu is the frozen score's primary
                    # (as nc_post copied it: loop_area.official_primaries); a missing official value stays missing
                    official = _g(pe, 'loop_area', 'official_primaries', u)
                    if official is None and sc is not None and po is None:
                        official = _g(sc, 'primaries', f'{u}_vs_{em}', 'primary')
                    d_r = official if _pt(official) is not None else dict(point=None, status=(official or {}).get('status') or (post_r or {}).get('status') or 'not available')
                    src = 'score primaries (official, frozen mlb)'
                else:
                    d_r, src = post_r, 'nc_post'                          # every other protocol: nc_post on that window
                r.update(periodic=True, reference_stationary=_g(cyc0, 'truth_test', 'passed'), comparison=cyc0.get('comparison'),
                         r=m.get('rel_A_m'), r_ci95=m.get('rel_A_m_ci95'), stationary=_g(m, 'stationary_test', 'passed'),
                         r_emulator=me.get('rel_A_m'), stationary_emulator=_g(me, 'stationary_test', 'passed'), r_fss_t=_g(cyc0, 'methods', 'fss_t', 'rel_A_m'),
                         window_cycles=ph.get('window_cycles'), E_m2_phase=pm.get('E_m2_phase'), E_m2_phase_ci95=pm.get('E_m2_phase_ci95'),
                         E_m2_phase_floor=pm.get('noise_floor'), E_m2_phase_emulator=(_g(ph, 'methods', em) or {}).get('E_m2_phase'), **{'class': pm.get('class')},
                         D_r_emu=d_r, D_r_emu_source=src, D_r_emu_post=post_r, D_r_fss=_g(pe, 'loop_area', 'units', u, 'D_r_fss'))
            else:
                r['periodic'] = False
            rows.append(r)
    assert len(rows) == len(plan) * len(units), (out, len(rows))
    va = verdicts(any_sc, ext, str(any_b / 'score_i9.json')) if any_sc else dict(status='no score', n_compared=0, disagreements=[])
    return dict(contract=k, production=not smoke, units=list(units), training_failed=failed, unverified_failure_markers=unverified,
                n_rows=len(rows), rows=rows, missing=missing, problems=problems, gate=(any_sc or {}).get('frozen_point_reproduction'),
                notes=(any_sc or {}).get('notes'), primary_protocol=pk, verdict_agreement=va)


def seed_stats(rows):
    """Mean and sample SD over model seeds (one row per seed of one data set and protocol)."""
    d = dict(E_m2_mpnn=mean_sd([_pt(r.get('E_m2_full_record')) for r in rows]),
             E_m2_emulator_same_seed=mean_sd([_pt(r.get('E_m2_full_record_emulator')) for r in rows]))
    if rows and rows[0].get('periodic'):
        d.update(abs_r_mpnn=mean_sd([abs(r['r']) for r in rows if r.get('r') is not None]),
                 abs_r_emulator_same_seed=mean_sd([abs(r['r_emulator']) for r in rows if r.get('r_emulator') is not None]))
    return d


def contract0_n3(path=N3_SCORE):
    """N3 on NN data set 0 (Q3): MPNN and emulator E_m2 per protocol and |r| on the periodic protocols, per seed and as
    mean / SD over seeds. Read-only."""
    if not Path(path).exists():
        return dict(status=f'{path} missing')
    sc = json.loads(Path(path).read_text()); out = dict(source=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), protocols={})
    for key, e in sorted(sc['protocols'].items()):
        sm = e['summary']; cyc = e.get('cycles') or {}
        em = {j: _g(sm, f'mpnn_s{j}', 'E_m2', 'point') for j in (1, 2, 3)}; ee = {j: _g(sm, emu_of(j), 'E_m2', 'point') for j in (1, 2, 3)}
        d = dict(E_m2_mpnn=em, E_m2_emulator=ee, E_m2_mpnn_stats=mean_sd(em.values()), E_m2_emulator_stats=mean_sd(ee.values()))
        if cyc:
            rm = {j: _g(cyc, 'methods', f'mpnn_s{j}', 'rel_A_m') for j in (1, 2, 3)}; re_ = {j: _g(cyc, 'methods', emu_of(j), 'rel_A_m') for j in (1, 2, 3)}
            d.update(r_mpnn=rm, r_emulator=re_, abs_r_mpnn_stats=mean_sd([abs(x) for x in rm.values() if x is not None]),
                     abs_r_emulator_stats=mean_sd([abs(x) for x in re_.values() if x is not None]))
        out['protocols'][key] = d
    return out


def _pt(x):
    return x.get('point') if isinstance(x, dict) else None


def _excl(x):
    ci = x.get('ci95') if isinstance(x, dict) else None
    return 0 if not ci else (1 if ci[0] > 0 else (-1 if ci[1] < 0 else 0))


def _rng(v):
    v = [x for x in v if x is not None]
    return [min(v), max(v)] if v else None


def counts(rows, n):
    """Fixed-denominator counts of one protocol over a row set (n planned units)."""
    de = [r['D_E_emu'] for r in rows if _pt(r.get('D_E_emu')) is not None]
    df = [r['D_E_fss'] for r in rows if _pt(r.get('D_E_fss')) is not None]
    c = dict(n_planned=n, n_E_m2=sum(1 for r in rows if _pt(r.get('E_m2_full_record')) is not None),
             E_m2_mpnn_range=_rng([_pt(r.get('E_m2_full_record')) for r in rows]),
             E_m2_emulator_range=_rng([_pt(r.get('E_m2_full_record_emulator')) for r in rows]),
             D_E_emu_negative=sum(1 for x in de if x['point'] < 0), D_E_emu_positive=sum(1 for x in de if x['point'] > 0),
             D_E_emu_ci_below_0=sum(1 for x in de if _excl(x) < 0), D_E_emu_ci_above_0=sum(1 for x in de if _excl(x) > 0),
             D_E_fss_negative=sum(1 for x in df if x['point'] < 0), D_E_emu_not_available=n - len(de))
    if rows and rows[0].get('periodic'):
        av = [r for r in rows if r.get('r') is not None]; dr = [r['D_r_emu'] for r in rows if _pt(r.get('D_r_emu')) is not None]
        c.update(n_reference_stationary_rows=sum(1 for r in rows if r.get('reference_stationary')), n_stationary=sum(1 for r in rows if r.get('stationary')),
                 n_steady_state=sum(1 for r in rows if r.get('class') == 'steady_state'), n_r=len(av), abs_r_range=_rng([abs(r['r']) for r in av]),
                 D_r_emu_negative=sum(1 for x in dr if x['point'] < 0), D_r_emu_positive=sum(1 for x in dr if x['point'] > 0),
                 D_r_emu_ci_excludes_0=sum(1 for x in dr if _excl(x) != 0), D_r_emu_not_available=n - len(dr),
                 closer_than_fss_t=sum(1 for r in av if r.get('r_fss_t') is not None and abs(r['r']) < abs(r['r_fss_t'])),
                 E_m2_phase_range_steady_state=_rng([r['E_m2_phase'] for r in rows if r.get('class') == 'steady_state']),
                 E_m2_phase_range_finite_window=_rng([r['E_m2_phase'] for r in rows if r.get('class') == 'finite_window']))
    return c


def summarize(outs, n3_score=N3_SCORE, post_name='nc_post.json'):
    tasks = [load(o, post_name) for o in outs]
    rows = [r for t in tasks for r in t['rows']]
    if all(t['production'] for t in tasks):   # Audit B2: fixed grid, 30 rows per data set (60 for the two data sets)
        assert all(t['n_rows'] == ROWS_PER_TASK for t in tasks) and len(rows) == ROWS_PER_TASK * len(tasks), [t['n_rows'] for t in tasks]
        assert len({t['contract'] for t in tasks}) == len(tasks)
    prots = sorted({r['protocol'] for r in rows})
    per = {p: dict(all=counts([r for r in rows if r['protocol'] == p], N_PLANNED),
                   **{f'contract_{t["contract"]}': counts([r for r in t['rows'] if r['protocol'] == p], len(t['units'])) for t in tasks}) for p in prots}
    st = {f'contract_{t["contract"]}': {p: seed_stats([r for r in t['rows'] if r['protocol'] == p]) for p in prots} for t in tasks}
    n_units = sum(len(t['units']) for t in tasks)
    return dict(schema='nc12_summary_v3', n_planned=N_PLANNED, n_rows=len(rows), n_units_in_outputs=n_units, tasks=[{k: v for k, v in t.items() if k != 'rows'} for t in tasks],
                per_protocol=per, seed_stats=st, contract0_n3=contract0_n3(n3_score), rows=rows)


def fmt(x, f='{:+.3f}'):
    if isinstance(x, dict):
        p = x.get('point')
        if p is None:
            return 'n/a'
        ci = x.get('ci95'); return f.format(p) + (f' [{f.format(ci[0])}, {f.format(ci[1])}]' if ci else '')
    return 'n/a' if x is None else f.format(x)


def markdown(S):
    L = ['# backbone_nn_c12 summary (MPNN on NN data sets 1 and 2)', '',
         f'Fixed denominator {S["n_planned"]} units (2 data sets x 3 model seeds); {S["n_rows"]} rows (fixed grid); not-available units stay in the denominator. '
         'Values, intervals and counts only (no pass / fail rule). D < 0: the MPNN is closer to the reference than the comparator.', '']
    for t in S['tasks']:
        L.append(f'- data set {t["contract"]}: training failed {t["training_failed"] or "none"} (unverified markers {t["unverified_failure_markers"] or "none"}); '
                 f'missing files {t["missing"] or "none"}; problems {t["problems"] or "none"}; frozen-point gate {t["gate"]}; notes {t["notes"]}')
    L += ['', '## Stationarity verdicts: ours vs the existing score (ours are used)', '']
    for t in S['tasks']:
        va = t['verdict_agreement']
        L.append(f'- data set {t["contract"]}: {va.get("n_compared")} verdicts compared, {len(va.get("disagreements") or [])} differ'
                 + ''.join(f'; {d["protocol"]} {d["method"]}: ours {d["ours"]}, existing {d["existing"]}' for d in va.get('disagreements') or []))
    ms = lambda d: 'n/a' if not d or d['mean'] is None else (f'{d["mean"]:.4f}' + (f' ± {d["sd"]:.4f}' if d['sd'] is not None else '') + f' (n={d["n"]})')
    L += ['', '## Mean ± sample SD over model seeds (per data set)', '']
    for c, per in S['seed_stats'].items():
        for p, d in per.items():
            s = f'- data set {c.split("_")[1]} {p}: E^log MPNN {ms(d["E_m2_mpnn"])}, same-seed emulator {ms(d["E_m2_emulator_same_seed"])}'
            if 'abs_r_mpnn' in d:
                s += f'; |r| MPNN {ms(d["abs_r_mpnn"])}, emulator {ms(d["abs_r_emulator_same_seed"])}'
            L.append(s)
    n3 = S.get('contract0_n3') or {}
    L += ['', '## N3, NN data set 0 (Q3; read-only)', '']
    for p, d in (n3.get('protocols') or {}).items():
        s = f'- {p}: E^log MPNN {ms(d["E_m2_mpnn_stats"])}, emulator {ms(d["E_m2_emulator_stats"])}'
        if 'abs_r_mpnn_stats' in d:
            s += f'; |r| MPNN {ms(d["abs_r_mpnn_stats"])}, emulator {ms(d["abs_r_emulator_stats"])}'
        L.append(s)
    if not n3.get('protocols'):
        L.append(f'- {n3.get("status")}')
    L += ['', '## Per protocol, all six units', '']
    for p, c in S['per_protocol'].items():
        a = c['all']
        s = (f'- {p}: E_m2 MPNN {fmt(a["E_m2_mpnn_range"][0], "{:.3f}") if a["E_m2_mpnn_range"] else "n/a"}-'
             f'{fmt(a["E_m2_mpnn_range"][1], "{:.3f}") if a["E_m2_mpnn_range"] else "n/a"} (emulator '
             f'{fmt(a["E_m2_emulator_range"][0], "{:.3f}") if a["E_m2_emulator_range"] else "n/a"}-{fmt(a["E_m2_emulator_range"][1], "{:.3f}") if a["E_m2_emulator_range"] else "n/a"}); '
             f'D_E_emu negative {a["D_E_emu_negative"]}/{a["n_planned"]}, interval below 0 {a["D_E_emu_ci_below_0"]}, above 0 {a["D_E_emu_ci_above_0"]}, '
             f'not available {a["D_E_emu_not_available"]}; D_E_fss negative {a["D_E_fss_negative"]}/{a["n_planned"]}')
        if 'n_r' in a:
            s += (f'; reference stationary in {a["n_reference_stationary_rows"]}/{a["n_planned"]} rows, unit stationary {a["n_stationary"]}, steady_state {a["n_steady_state"]}, '
                  f'r available {a["n_r"]}/{a["n_planned"]}, |r| range {a["abs_r_range"]}, D_r_emu negative {a["D_r_emu_negative"]}, positive {a["D_r_emu_positive"]}, '
                  f'interval excludes 0 {a["D_r_emu_ci_excludes_0"]}, not available {a["D_r_emu_not_available"]}; |r| < |r_fss_t| {a["closer_than_fss_t"]}')
        L.append(s)
    L += ['', '## Per unit', '']
    for r in S['rows']:
        s = (f'- d{r["contract"]} {r["protocol"]} {r["unit"]} (vs {r["emulator_unit"]}; {r["status"]}): E_m2 {fmt(_pt(r["E_m2_full_record"]), "{:.4f}")} '
             f'(emulator {fmt(_pt(r["E_m2_full_record_emulator"]), "{:.4f}")}), D_E_emu {fmt(r["D_E_emu"], "{:+.4f}")}, D_E_fss {fmt(r["D_E_fss"], "{:+.4f}")}')
        if r.get('periodic'):
            s += (f'; reference stationary {r["reference_stationary"]}, unit stationary {r["stationary"]}, class {r["class"]}, '
                  f'r {fmt(dict(point=r["r"], ci95=r["r_ci95"]))} (emulator {fmt(r["r_emulator"])}, fss_t {fmt(r["r_fss_t"])}), '
                  f'D_r_emu {fmt(r["D_r_emu"])} [{r["D_r_emu_source"]}], D_r_fss {fmt(r["D_r_fss"])}, '
                  f'E_m2_phase {fmt(dict(point=r["E_m2_phase"], ci95=r["E_m2_phase_ci95"]), "{:.4f}")} (floor {fmt(r["E_m2_phase_floor"], "{:.4f}")}, window {r["window_cycles"]})')
        L.append(s)
    L += ['', 'Interpretation limits: PLAN.md section 8 (descriptive counts; nominal intervals are not a family-wise test; seed pairing does not control training randomness).']
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', nargs='*', default=[str(HERE / 'OUT_nc1'), str(HERE / 'OUT_nc2')]); ap.add_argument('--write')
    a = ap.parse_args(argv)
    S = summarize(a.out)
    if '--out' not in (sys.argv[1:] if argv is None else argv):
        assert S['n_rows'] == 2 * ROWS_PER_TASK, S['n_rows']                 # the production summary: 60 rows
    if a.write:
        d = Path(a.write)
        for name, text in (('SUMMARY.json', json.dumps(S, indent=1, default=float)), ('SUMMARY.md', markdown(S))):
            tmp = d / f'.{name}.tmp.{os.getpid()}'; tmp.write_text(text); os.replace(tmp, d / name)   # atomic (audit M3)
        print('wrote', d / 'SUMMARY.md')
    else:
        print(markdown(S))
    return 0


if __name__ == '__main__':
    sys.exit(main())
