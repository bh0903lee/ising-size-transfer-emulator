"""rf_match_j2 summary (read-only, CPU, after lock / score / rf_post.py): SUMMARY.md and SUMMARY.json.

  python -B rf_summary.py [--write DIR] [--root DIR] [--allow-unfrozen]       (--root / --allow-unfrozen: tests only)

Fixed grid (PLAN.md section 8; lessons of backbone_nn_c12's audit B2): for every BLOCK (arm x stage) the rows are
3 data sets x model seeds 1-3 = 9 units, whatever happened:
  a/p200 (emulator AR4-RF9, P = 200), ap/p200 (AR4-RF9 width 40, a parameter budget similar to AR4-RF5 and to the
  radius-7 MPNN) and b/p200 (MPNN radius 2, P = 200) are the required blocks (PLAN.md 10.1); a/p400, ap/p400, b/p400 are
  held (P = 400 not run in this GO): listed as 'not run (held)' with their 9 rows, never dropped silently. A required
  block without output is 'NOT RUN (required)'.
  complete (SUMMARY.json, per block and overall) = every required block has n_ok + n_training_failed == 9; otherwise the
  SUMMARY.md title says PARTIAL.
Each row has a status:
  ok               the unit's base (OUT/i9, or OUT/subsets/<alias>/i9 after a failed unit) holds score_i9.json and a valid
                   rf_post.json (Audit C3: provenance inputs = rf_post.input_hashes of the files now, i.e. our score and
                   lock, the external lock and truth manifest, the radius-7 reference score and lock; cfg_sha256 = the
                   base's cfg_effective.json; code gate = sha256 of FREEZE_MANIFEST.json unless --allow-unfrozen; nboot =
                   the config's nboot_i9), its protocol entry holds the unit record (units[u]) and r keys of u, emu and
                   mp7, and the unit's selection record is the file recorded in the base's LOCK.json code map (Audit C2)
  training_failed  a VERIFIED TRAINING_FAILED marker (G1 j2_mlb.training_failed: bound to the unit's build identity);
                   the unit stays in the denominator, every value None
  missing:<what>   anything else (no output folder of the task, no lock, no score, no rf_post, invalid rf_post, no unit
                   record, selection record not locked): listed in
                   'missing' with the reason; values None
Row values (rf_post.json; protocol key hyst_L128 for p200, hystslow_L128 for p400):
  r, stationary (unit), reference_stationary; r and stationarity of the same-seed AR4-RF5 emulator unit (emu) and of the
  same-seed radius-7 MPNN unit (mp7); D_r_emu, D_r_mp7 = |r_new| - |r_ref| (point, 95 % interval, or 'not available' with
  the reason); E_m2_phase of new / emu / mp7 (point, interval); D_Eph_emu, D_Eph_mp7 (point, interval, class).
  Sign: D > 0 means the NEW unit is FARTHER from the reference chains than the comparison unit.
  One-step held-out NLL (nats per coarse site, the chain split of the data set's emulator run; written by the frozen
  train_candidate into the selection records, read after the lock; the new unit's value ONLY for ok rows): selected checkpoint (val_nll of the chosen
  candidate) and lowest over all candidates of the unit (all noise levels; the number of candidates is reported), for the new unit, the same-seed emulator
  (protocol_j2/C_OUT/s<k>/pred/emu_s<j>_selection.json) and the same-seed radius-7 MPNN
  (backbone_j2_potts/OUT_j2_s<k>/s<k>/pred/j<k>mpnn_s<j>_selection.json); differences new - emu, new - mp7.
Block statistics (denominator 9, and 3 per data set): number of rows ok / training_failed / missing / not run; for |r|,
E_m2_phase and NLL the mean and sample SD (ddof = 1; None when n < 2) over the rows where the value is defined, with n,
for new / emu / mp7 (NLL of emu / mp7: over the rows where the new unit's NLL is defined, i.e. the paired rows;
the all-9-row reference means are kept separately as nll_*_ref_all9); for every contrast: n available, n not available, n negative, n positive, n with interval excluding 0.
No pass / fail rule (PLAN.md section 8).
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
KS, SEEDS = (0, 1, 2), (1, 2, 3)
BLOCKS = [('a', 'p200', True), ('ap', 'p200', True), ('b', 'p200', True), ('a', 'p400', False), ('ap', 'p400', False), ('b', 'p400', False)]
PROT = dict(p200='hyst_L128', p400='hystslow_L128')
ALIAS = dict(a='r{k}rf9', ap='r{k}rf9p', b='r{k}mp2')
ARM_NAME = dict(a='emulator AR4-RF9 (coarse radius 4; radius, depth and parameter count change together vs AR4-RF5)',
                ap='emulator AR4-RF9, similar parameter budget (48,085 vs AR4-RF5 46,085 and radius-7 MPNN 47,653; radius 4 vs 7)',
                b='MPNN, 2 processor steps (radius 2; same radius as AR4-RF5)')
CONTRASTS = ('D_r_emu', 'D_r_mp7', 'D_Eph_emu', 'D_Eph_mp7', 'D_nll_sel_emu', 'D_nll_sel_mp7', 'D_nll_min_emu', 'D_nll_min_mp7')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _rj(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def task_out(root, arm, k, stage):
    return Path(root) / (f'OUT_{arm}{k}' + ('' if stage == 'p200' else '_p400'))


def _nll(ch, allv):
    allv = [float(x) for x in allv if isinstance(x, (int, float))]
    return dict(selected=float(ch) if isinstance(ch, (int, float)) else None, lowest=min(allv) if allv else None, n_candidates=len(allv))


def nll_mlb(sel):
    """selected val_nll, lowest val_nll over every candidate of every noise level, and the number of candidates (audit m7:
    a lowest value over more candidates is lower by construction) of an mlb selection record."""
    if not sel:
        return dict(selected=None, lowest=None, n_candidates=0)
    return _nll(_g(sel, 'chosen', 'val_nll'), [c.get('val_nll') for v in (sel.get('per_noise') or {}).values() for c in v.get('candidates') or []])


def nll_emu(sel):
    """Same for an I5 emulator selection record (h2hlib.select_and_train format)."""
    if not sel:
        return dict(selected=None, lowest=None, n_candidates=0)
    return _nll(_g(sel, 'chosen', 'val_nll'), [c.get('val_nll') for c in sel.get('candidates') or []])


def failed_marker_ok(out, cfg, k, u):
    """G1 rule: a TRAINING_FAILED marker counts only if bound to the unit's current build identity."""
    f = out / f's{k}' / 'pred' / f'{u}_TRAINING_FAILED.json'
    if not f.exists():
        return False
    sys.path.insert(0, str(HERE))
    import rflib
    mlb = rflib.register()
    import j2_mlb
    return j2_mlb.training_failed(mlb, cfg, out, k, u)


def base_of(out, u):
    """The locked base holding unit u: OUT/i9 if its config lists u, else OUT/subsets/<alias>/i9."""
    for b in [out / 'i9'] + sorted((out / 'subsets').glob('*/i9')):
        c = _rj(b.parent / ('cfg_effective.json' if b == out / 'i9' else 'cfg.json'))
        if c and u in {f'{f}_s{j}' for f in c['families'] for j in c['model_seeds']} and (b / 'LOCK.json').exists():
            return b, c
    return None, None


def post_problems(post, base, cfg, allow_unfrozen):
    """Audit C3: the rf_post record is bound to the files now (rf_post.input_hashes), to the base's cfg_effective.json and
    (unless allow_unfrozen) to the freeze record FREEZE_MANIFEST.json."""
    sys.path.insert(0, str(HERE))
    import rf_freeze
    import rf_post
    bad = []; score_path = base / 'score_i9.json'
    if _g(post, 'provenance', 'inputs', 'score_sha256') != sha(score_path):
        bad.append('rf_post provenance does not match the score file')
    try:
        now = rf_post.input_hashes(base, rf_post.rpath(cfg['i9_run']), rf_post.rpath(cfg['rf']['ref_mpnn7']['base']))
    except (OSError, KeyError, TypeError) as e:
        now = f'unavailable ({e})'
    if _g(post, 'provenance', 'inputs') != now:
        bad.append('rf_post provenance inputs differ from the files now (our lock / external lock / truth manifest / reference score or lock)')
    ce = base.parent / 'cfg_effective.json'
    if not ce.exists() or post.get('cfg_sha256') != sha(ce):
        bad.append('rf_post cfg_sha256 is not the base cfg_effective.json')
    if not allow_unfrozen:
        m = Path(rf_freeze.MANIFEST)
        if not m.exists() or post.get('code_gate') != dict(freeze_manifest_sha256=sha(m)):
            bad.append('rf_post code gate is not the freeze record (sha256 of FREEZE_MANIFEST.json)')
    if _g(post, 'provenance', 'nboot') != int(cfg.get('nboot_i9', 1000)) and not allow_unfrozen:
        bad.append('rf_post nboot differs from the config')
    return bad


def _c(d):
    """Contrast cell: point, interval, status (and class for E_m2_phase contrasts)."""
    if not isinstance(d, dict):
        return dict(point=None, ci95=None, status='absent')
    return dict(point=d.get('point'), ci95=d.get('ci95'), status=d.get('status') or ('ok' if d.get('point') is not None else 'not available'),
                **({'class': d['class']} if 'class' in d else {}))


def row(root, arm, k, j, stage, allow_unfrozen, missing):
    a = ALIAS[arm].format(k=k); u = f'{a}_s{j}'; emu = 'emu' if j == 1 else f'emu_s{j}'; mp7 = f'j{k}mpnn_s{j}'; key = PROT[stage]
    r = dict(block=f'{arm}/{stage}', arm=arm, stage=stage, data_set=k, seed=j, unit=u, protocol=key, ref_emu=emu, ref_mp7=mp7, status=None)
    # NLL of the references (always available: earlier, locked studies)
    r['nll'] = dict(emu=nll_emu(_rj(NEXT / 'protocol_j2' / 'C_OUT' / f's{k}' / 'pred' / f'emu_s{j}_selection.json')),
                    mp7=nll_mlb(_rj(NEXT / 'backbone_j2_potts' / f'OUT_j2_s{k}' / f's{k}' / 'pred' / f'j{k}mpnn_s{j}_selection.json')),
                    new=dict(selected=None, lowest=None, n_candidates=0))
    out = task_out(root, arm, k, stage)
    if not out.exists():
        r['status'] = 'not run'; return r
    cfg = _rj(out / 'cfg_effective.json')
    if cfg is None:
        r['status'] = 'missing:cfg_effective'; missing.append(f'{out}/cfg_effective.json'); return r
    if failed_marker_ok(out, cfg, k, u):
        r['status'] = 'training_failed'; return r
    base, bc = base_of(out, u)
    if base is None:
        r['status'] = 'missing:lock'; missing.append(f'{out}: no locked base holds {u}'); return r
    sp, pp = base / 'score_i9.json', base / 'rf_post.json'
    if not sp.exists():
        r['status'] = 'missing:score'; missing.append(str(sp)); return r
    post = _rj(pp)
    if post is None:
        r['status'] = 'missing:rf_post'; missing.append(str(pp)); return r
    bad = post_problems(post, base, bc, allow_unfrozen)
    if bad:
        r['status'] = 'missing:rf_post invalid'; missing.append(f'{pp}: ' + '; '.join(bad)); return r
    e = _g(post, 'protocols', key)
    if e is None:
        r['status'] = f'missing:{key} not in rf_post'; missing.append(f'{pp}: {key}'); return r
    if u not in (e.get('units') or {}) or any(n not in (e.get('r') or {}) for n in (u, emu, mp7)):   # Audit C3: keys must exist
        r['status'] = 'missing:unit record'; missing.append(f'{pp}: {key}: no record of {u} / {emu} / {mp7}'); return r
    selp = base.parent / f's{k}' / 'pred' / f'{u}_selection.json'; code = (_rj(base / 'LOCK.json') or {}).get('code') or {}
    if not selp.exists() or (code.get(str(selp.resolve())) or code.get(str(selp))) != sha(selp):   # Audit C2: locked record only
        r['status'] = 'missing:selection not locked'; missing.append(f'{selp}: not the file recorded in {base / "LOCK.json"}'); return r
    sel = _rj(selp); r['nll']['new'] = nll_mlb(sel); r['chosen'] = _g(sel, 'chosen')
    r['status'] = 'ok'; r['window_r'] = e.get('window_r'); r['window_phase'] = e.get('window_phase')
    r['reference_stationary'] = e.get('reference_stationary'); r['reference_verdict_agreement'] = e.get('reference_verdict_agreement')
    for tag, n in (('new', u), ('emu', emu), ('mp7', mp7)):
        r[f'r_{tag}'] = _g(e, 'r', n); r[f'stationary_{tag}'] = _g(e, 'stationary', n)
        ep = _g(e, 'E_m2_phase', n) or {}; r[f'E_m2_phase_{tag}'] = dict(point=ep.get('point'), ci95=ep.get('ci95'))
    uc = _g(e, 'units', u) or {}
    for c in ('D_r_emu', 'D_r_mp7', 'D_Eph_emu', 'D_Eph_mp7'):
        r[c] = _c(uc.get(c))
    return r


def _nll_contrasts(r):
    for which in ('selected', 'lowest'):
        tag = 'sel' if which == 'selected' else 'min'
        for ref in ('emu', 'mp7'):
            a, b = r['nll']['new'][which], r['nll'][ref][which]
            r[f'D_nll_{tag}_{ref}'] = dict(point=(a - b) if a is not None and b is not None else None, ci95=None,
                                          status='ok' if a is not None and b is not None else 'not available')


def _ms(v):
    v = [x for x in v if x is not None]
    return dict(n=len(v), mean=statistics.fmean(v) if v else None, sd=statistics.stdev(v) if len(v) > 1 else None)


def defined_r(r, tag):
    """r of a method is defined iff the reference chains and that method are periodic-stationary on the window (score verdicts)."""
    return r.get(f'r_{tag}') is not None and bool(r.get(f'stationary_{tag}')) and bool(r.get('reference_stationary'))


def stats(rows):
    s = dict(n_planned=len(rows), n_ok=sum(r['status'] == 'ok' for r in rows), n_training_failed=sum(r['status'] == 'training_failed' for r in rows),
             n_not_run=sum(r['status'] == 'not run' for r in rows), n_missing=sum(str(r['status']).startswith('missing') for r in rows))
    for tag in ('new', 'emu', 'mp7'):
        s[f'abs_r_{tag}'] = _ms([abs(r[f'r_{tag}']) if defined_r(r, tag) else None for r in rows])
        s[f'E_m2_phase_{tag}'] = _ms([_g(r, f'E_m2_phase_{tag}', 'point') for r in rows])
        for w in ('selected', 'lowest'):   # Audit C2: reference NLL over the paired rows (new value defined) only
            s[f'nll_{w}_{tag}'] = _ms([r['nll'][tag][w] if r['nll']['new'][w] is not None else None for r in rows])
            if tag != 'new':
                s[f'nll_{w}_{tag}_ref_all9'] = _ms([r['nll'][tag][w] for r in rows])
    for c in ('D_Eph_emu', 'D_Eph_mp7'):   # audit m4: E_m2_phase values mix two classes; the counts are reported with the means
        s[f'{c}_class_counts'] = {k: sum(r.get(c, {}).get('class') == k for r in rows) for k in ('steady_state', 'finite_window')}
    for tag in ('new', 'emu', 'mp7'):
        s[f'nll_n_candidates_{tag}'] = sorted({r['nll'][tag]['n_candidates'] for r in rows if r['nll'][tag]['n_candidates'] and r['nll']['new']['selected'] is not None})
    for c in CONTRASTS:
        pts = [r.get(c, {}).get('point') for r in rows]; cis = [r.get(c, {}).get('ci95') for r in rows]
        s[c] = dict(_ms(pts), n_not_available=sum(p is None for p in pts), n_negative=sum(p is not None and p < 0 for p in pts),
                    n_positive=sum(p is not None and p > 0 for p in pts),
                    n_ci_excludes_0=sum(bool(ci) and (ci[0] > 0 or ci[1] < 0) for ci in cis))
    return s


def summarize(root=HERE, allow_unfrozen=False):
    missing = []; rows = []; blocks = {}
    for arm, stage, required in BLOCKS:
        br = []
        for k in KS:
            for j in SEEDS:
                r = row(root, arm, k, j, stage, allow_unfrozen, missing); _nll_contrasts(r); br.append(r)
        assert len(br) == 9
        run = any(r['status'] != 'not run' for r in br); st = stats(br)
        blocks[f'{arm}/{stage}'] = dict(arm=arm, arm_name=ARM_NAME[arm], stage=stage, protocol=PROT[stage], required=required,
                                        status='run' if run else ('NOT RUN (required)' if required else 'not run (held: P = 400 not in this GO)'),
                                        complete=st['n_ok'] + st['n_training_failed'] == 9,
                                        all=st, **{f'data_set_{k}': stats([r for r in br if r['data_set'] == k]) for k in KS})
        rows += br
    assert len(rows) == 9 * len(BLOCKS)
    complete = all(B['complete'] for B in blocks.values() if B['required'])
    return dict(schema='rf_match_summary_v1', complete=complete, definition=__doc__.split('Fixed grid')[1].strip(), blocks=blocks, rows=rows, missing=missing,
                allow_unfrozen=bool(allow_unfrozen))


def _f(x, nd=4):
    return '-' if x is None else (f'{x:+.{nd}f}' if isinstance(x, float) else str(x))


def _ci(c):
    return '-' if not c or c.get('point') is None else f"{c['point']:+.4f}" + (f" [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]" if c.get('ci95') else '')


def markdown(S):
    L = ['# rf_match_j2 summary' + ('' if S.get('complete') else ' (PARTIAL: a required block is not complete)'), '', 'Fixed denominator: 9 units per block (3 data sets x model seeds 1-3). D > 0 = the new unit is farther '
         'from the reference chains than the comparison unit (emu = AR4-RF5 emulator, mp7 = radius-7 MPNN, same model seed). No pass / fail rule.',
         'The paired same-seed contrasts (D_*) are the primary quantities. Means of |r| per method are over the rows where THAT method is '
         'defined (n given), which can be other rows than the new unit\'s. E_m2_phase contrasts carry a class (steady_state / finite_window; counts '
         'given). The lowest NLL is a minimum over a different number of candidates per family (counts given): more candidates give a lower minimum.', '']
    for b, B in S['blocks'].items():
        a = B['all']
        L += [f"## {b}: {B['arm_name']}, {B['protocol']} ({B['status']}{'' if B['complete'] or not B['required'] else ', PARTIAL'})", '',
              f"rows ok {a['n_ok']}, training failed {a['n_training_failed']}, missing {a['n_missing']}, not run {a['n_not_run']} (of {a['n_planned']})", '']
        if B['status'] != 'run':
            continue
        L += ['| data set | seed | status | r new | r emu | r mp7 | D_r_emu | D_r_mp7 | E_ph new | D_Eph_emu | D_Eph_mp7 | NLL sel new - emu | NLL sel new - mp7 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in S['rows']:
            if r['block'] != b:
                continue
            L.append(f"| {r['data_set']} | {r['seed']} | {r['status']} | {_f(r.get('r_new'))} | {_f(r.get('r_emu'))} | {_f(r.get('r_mp7'))} | "
                     f"{_ci(r.get('D_r_emu'))} | {_ci(r.get('D_r_mp7'))} | {_f(_g(r, 'E_m2_phase_new', 'point'))} | {_ci(r.get('D_Eph_emu'))} | "
                     f"{_ci(r.get('D_Eph_mp7'))} | {_f(r['D_nll_sel_emu']['point'], 6)} | {_f(r['D_nll_sel_mp7']['point'], 6)} |")
        L += ['', 'Mean ± sample SD over defined rows (n):', '']
        L.append('- NLL means of emu / mp7: over the rows where the new unit has a (locked) NLL; all 9 rows: '
                 + ', '.join(f"{w} {t} {_f(a[f'nll_{w}_{t}_ref_all9']['mean'])} (n {a[f'nll_{w}_{t}_ref_all9']['n']})" for w in ('selected', 'lowest') for t in ('emu', 'mp7')))
        for key in ('abs_r', 'E_m2_phase', 'nll_selected', 'nll_lowest'):
            L.append('- ' + key + ': ' + ', '.join(f"{t} {_f(a[f'{key}_{t}']['mean'])} ± {_f(a[f'{key}_{t}']['sd'])} (n {a[f'{key}_{t}']['n']})" for t in ('new', 'emu', 'mp7')))
        L.append('- E_m2_phase contrast classes: ' + ', '.join(f"{c} {a[f'{c}_class_counts']}" for c in ('D_Eph_emu', 'D_Eph_mp7')))
        L.append('- NLL candidate counts per unit: ' + ', '.join(f"{t} {a[f'nll_n_candidates_{t}']}" for t in ('new', 'emu', 'mp7')))
        for c in CONTRASTS:
            x = a[c]
            L.append(f"- {c}: mean {_f(x['mean'], 5)}, negative {x['n_negative']}, positive {x['n_positive']}, interval excludes 0 {x['n_ci_excludes_0']}, "
                     f"not available {x['n_not_available']}")
        L.append('')
    L += ['## Missing', ''] + ([f'- {m}' for m in S['missing']] or ['- none']) + ['']
    return '\n'.join(L)


def _write(p, text):
    tmp = p.with_name(f'.{p.name}.tmp.{os.getpid()}'); tmp.write_text(text); os.replace(tmp, p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write'); ap.add_argument('--root', default=str(HERE)); ap.add_argument('--allow-unfrozen', action='store_true')
    a = ap.parse_args(argv)
    S = summarize(Path(a.root), a.allow_unfrozen); md = markdown(S)
    if a.write:
        d = Path(a.write); _write(d / 'SUMMARY.json', json.dumps(S, indent=1, default=float)); _write(d / 'SUMMARY.md', md); print('wrote', d / 'SUMMARY.md')
    else:
        print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
