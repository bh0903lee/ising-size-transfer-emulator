"""N16 post-processor of the frozen dxi scorer's output (audit r1 S5; Audit r1 F08). Reads OUT_dxi/score.json and its
cfg only.

  python -B lk_post.py --out OUT_dxi        -> OUT_dxi/score_families.json, OUT_dxi/score_families.md

dxi names every learned model emu_s<k> and summarises them as seeds ('seed_range'). In N16 each role is a different
kernel FAMILY (cfg role_map). This script
  * renames every key / string 'emu_s<k>...' to '<family>...' (models, paired contrasts, s labels),
  * sets models[*].family to the family name and adds role, candidate, gate_passed, best_attempted from the cfg,
  * removes every 'seed_range' block (it would mix families),
  * ELIGIBILITY (F08). dxi computes r, E and the paired labels for every unit whether or not periodic stationarity is
    established. A number is a STEADY-STATE comparison only if stationarity is established on BOTH sides: the model
    rollout and the microscopic reference of the same size. Every model entry and every paired contrast gets
        eligibility = {model_stationary, truth_stationary, stationary_both, scope}
    with scope 'steady_state' (both established) or 'finite_window' (at least one side not established: the numbers
    describe the scored window only). Paired contrasts additionally record baseline_stationary (dxi's stationarity_m of
    the baseline curve; reported, not part of eligibility, exactly as dxi treats it) and, for finite-window units, the
    dxi label is moved to `label_finite_window` and `label` is set to 'not a steady-state comparison'.
    Per period, `steady_state` and `finite_window` list the model units and paired contrasts of each kind.
  * the table has separate sections for the two kinds and shows the reference's and the model's stationarity.
  * model-vs-model paired contrasts (internal audit r3 M2): lk_pair.compute adds per period `model_pairs` (B3 vs B4c,
    B4c vs B4, each kernel vs the emulator, ... = cfg n16_pairs) on the shared truth replicates, with the same
    eligibility rule (truth and BOTH models stationary).
All numbers are copied unchanged; nothing is dropped. dxi's own score.md and fig_*.pdf are NOT used for N16.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

NOT_SS = 'not a steady-state comparison (stationarity not established on both sides)'


def rename(o, rmap, pat):
    f = lambda s: pat.sub(lambda m: rmap[m.group(1)], s) if isinstance(s, str) else s
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if k == 'seed_range':
                continue
            k2 = f(k)
            if k2 in out:
                raise RuntimeError(f'key collision after renaming: {k2}')
            out[k2] = rename(v, rmap, pat)
        return out
    if isinstance(o, list):
        return [rename(v, rmap, pat) for v in o]
    return f(o)


def _passed(block):
    """True only for an explicit stationarity pass; a missing block is 'not established'."""
    st = (block or {}).get('stationarity')
    return bool(isinstance(st, dict) and st.get('passed') is True)


def eligibility(r, model_name):
    L = str(r['models'][model_name]['L']) if 'L' in r['models'][model_name] else model_name.rsplit('_L', 1)[1]
    m = _passed(r['models'][model_name]); t = _passed((r.get('truth') or {}).get(L))
    return dict(model_stationary=m, truth_stationary=t, stationary_both=bool(m and t), scope='steady_state' if (m and t) else 'finite_window', truth_L=int(L))


def convert(sc, cfg):
    rmap = dict(cfg['role_map']); pat = re.compile(r'^(' + '|'.join(sorted(map(re.escape, rmap), key=len, reverse=True)) + r')(?=_|$)')
    if len(set(rmap.values())) != len(rmap):
        raise RuntimeError('role_map is not one-to-one')
    out = rename(sc, rmap, pat); inv = {v: k for k, v in rmap.items()}
    for P, r in out['P'].items():
        ss = dict(models=[], paired=[]); fw = dict(models=[], paired=[])
        for name, e in r['models'].items():
            fam = name.rsplit('_L', 1)[0]
            if fam not in inv:
                raise RuntimeError(f'unexpected model {name}')
            k = cfg['kernels'][inv[fam]]; el = eligibility(r, name)
            e.update(family=fam, role=inv[fam], candidate=k.get('candidate') or (f"reference net, sha256 {k['sha256'][:12]}" if k.get('sha256') else None), gate_passed=k.get('gate_passed'), best_attempted=k.get('best_attempted'),
                     reference_model=k.get('type') is not None and k.get('type') not in ('lk', 'lk_b0'), eligibility=el)
            (ss if el['stationary_both'] else fw)['models'].append(name)
        for Lt, bases in (r.get('baselines') or {}).items():
            for base, b in bases.items():
                for name, con in (b.get('paired') or {}).items():
                    if name not in r['models']:
                        raise RuntimeError(f'paired contrast for an unknown model {name}')
                    el = dict(r['models'][name]['eligibility'], baseline_stationary=b.get('stationarity_m'))
                    for q in con.values():
                        if isinstance(q, dict) and 'label' in q and not el['stationary_both']:
                            q['label_finite_window'] = q['label']; q['label'] = NOT_SS
                    con['eligibility'] = el
                    (ss if el['stationary_both'] else fw)['paired'].append([Lt, base, name])
        r['steady_state'] = ss; r['finite_window'] = fw
    out['n16'] = dict(role_map=rmap, selection_sha256=cfg.get('selection_sha256'),
                      note='roles renamed to family names; seed_range removed; numbers copied unchanged from score.json; steady-state comparisons = '
                           'stationarity established for BOTH the model and the reference of the same size, all other units are finite-window diagnostics')
    return out


def _c(e):
    return '—' if e is None or e.get('point') is None else (f"{e['point']:+.3f}" + (f" [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]" if e.get('ci95') else ''))


def table(out):
    yn = lambda b: 'established' if b else 'not established'
    head = ['| P | model | candidate | small-system gate | reference stationarity | model stationarity | r (95%) | E_m2 (E^log) | window <m2> ratio |', '|---|---|---|---|---|---|---|---|---|']
    phead = ['| P | L | baseline | model | reference stationarity | model stationarity | baseline stationarity | dE_m2 (95%) | label | d_abs_r (95%) | label |', '|---|---|---|---|---|---|---|---|---|---|---|']
    S = {'steady_state': [], 'finite_window': []}; Pq = {'steady_state': [], 'finite_window': []}
    for P in sorted(out['P'], key=int):
        r = out['P'][P]
        for name, e in sorted(r['models'].items()):
            el = e['eligibility']
            gate = 'emulator (reference)' if e.get('reference_model') else 'pass' if e.get('gate_passed') else 'best attempted' if e.get('best_attempted') else 'fail'
            S[el['scope']].append(f"| {P} | {name} | {e.get('candidate')} | {gate} | {yn(el['truth_stationary'])} | "
                                  f"{yn(el['model_stationary'])} | {_c(e.get('r'))} | {_c(e.get('E_m2'))} | {_c(e.get('m2_ratio'))} |")
        for kind in ('steady_state', 'finite_window'):
            for Lt, base, name in r[kind]['paired']:
                con = r['baselines'][Lt][base]['paired'][name]; el = con['eligibility']; lab = lambda q: (con.get(q) or {}).get('label' if kind == 'steady_state' else 'label_finite_window', '—')
                Pq[kind].append(f"| {P} | {Lt} | {base} | {name} | {yn(el['truth_stationary'])} | {yn(el['model_stationary'])} | {el['baseline_stationary']} | {_c(con.get('dE_m2'))} | {lab('dE_m2')} | {_c(con.get('d_abs_r'))} | {lab('d_abs_r')} |")
    o = ['# N16 driven response by kernel family (from dxi score.json; roles renamed; numbers unchanged)', '',
         '## Steady-state comparisons (periodic stationarity established for the reference AND the model)', ''] + (head + S['steady_state'] if S['steady_state'] else ['none']) + ['',
         '## Finite-window diagnostics (stationarity NOT established on at least one side; not steady-state comparisons)', ''] + (head + S['finite_window'] if S['finite_window'] else ['none']) + ['',
         '## Paired baseline contrasts, steady-state units', ''] + (phead + Pq['steady_state'] if Pq['steady_state'] else ['none']) + ['',
         '## Paired baseline contrasts, finite-window units (labels are finite-window descriptions only)', ''] + (phead + Pq['finite_window'] if Pq['finite_window'] else ['none'])
    mp = {'steady_state': [], 'finite_window': []}
    for P in sorted(out['P'], key=int):
        for nm, c in sorted((out['P'][P].get('model_pairs') or {}).items()):
            el = c['eligibility']; lab = lambda q: c[q].get('label' if el['scope'] == 'steady_state' else 'label_finite_window', '—')
            mp[el['scope']].append(f"| {P} | {c['a']} | {c['b']} | {yn(el['truth_stationary'])} | {yn(el['a_stationary'])} | {yn(el['b_stationary'])} | {_c(c['dE_m2'])} | {lab('dE_m2')} | {_c(c['d_abs_r'])} | {lab('d_abs_r')} |")
    mh = ['| P | a | b | reference stationarity | a stationarity | b stationarity | dE_m2 = E(a) - E(b) (95%) | label | d_abs_r = abs(r_a) - abs(r_b) (95%) | label |', '|---|---|---|---|---|---|---|---|---|---|']
    o += ['', '## Model-vs-model paired contrasts, steady-state (truth and both models stationary; shared truth replicates)', ''] + (mh + mp['steady_state'] if mp['steady_state'] else ['none'])
    o += ['', '## Model-vs-model paired contrasts, finite-window (labels are finite-window descriptions only)', ''] + (mh + mp['finite_window'] if mp['finite_window'] else ['none'])
    return '\n'.join(o) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True); a = ap.parse_args(argv); out = Path(a.out)
    raw = (out / 'score.json').read_bytes(); cfg = json.loads((out / 'cfg_effective.json').read_text())
    res = convert(json.loads(raw), cfg); res['n16']['score_json_sha256'] = hashlib.sha256(raw).hexdigest()
    if cfg.get('n16_pairs'):
        import lk_pair
        for P, v in lk_pair.compute(out, cfg, json.loads(raw)).items():
            res['P'][P]['model_pairs'] = v
    (out / 'score_families.json').write_text(json.dumps(res, indent=1)); (out / 'score_families.md').write_text(table(res))
    print(table(res))


if __name__ == '__main__':
    main()
