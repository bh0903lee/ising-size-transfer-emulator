"""Post-completion supplementary analyses of the tc precision diagnostic.

  item1  every method on the cells common to all methods, per size; macro average over the targets with a classical surrogate
  item2  targets J025 and J075: emulator v2 against GP-FSS, per seed
  item3  size-doubling ratios of the errors on fixed x sets
  item4  SD of the extrapolated emulator critical temperature Eext: tc's bootstrap against the joint bootstrap

Names: tc = the tc precision diagnostic (tc.py); main = the calibration experiment (reference/diag_calibration);
e2_* = GP-FSS evaluation runs; e1a_* = joint chain bootstrap of the emulator critical-temperature estimators
(E128, E256 = Binder crossings, Eext = their extrapolation); e0_* = reanalysis of the tc results.

Read-only. Inputs (below the data root):
  diag_tc_precision/results.json                                   (tc rows: emulator, classical, fss, truth_replica cells)
  diag_tc_precision/runs/e2_{NN,J015,J050}_eval001/results.json    (GP-FSS, frozen small-only fit, main truth)
  diag_tc_precision/post_tc/e2_{J025,J075}_blind_eval_20261009/results.json  (locked GP-FSS, tc truth)
  diag_tc_precision/runs/E2_BLIND_LOCK.txt                         (SHA256 lock of the J025/J075 fits)
  diag_tc_precision/runs/e1a_s{seed}_tc_001/results.json, diag_tc_precision/data/ecal_emu{seed}.json  (Eext)
  diag_tc_precision/post_tc/e0_tc_final_20261009/results.json      (reanalysis shared comparison, cross-check)

Metrics per cell: E_U = |U4_pred - U4_truth|, E_m = |m2_pred/m2_truth - 1| (GP-FSS relative_m2 is the same).
Cells are joined on (target, L, x) and require identical physical T (|dT| < 1e-8) across every method.
Descriptive only: truth, classical, FSS and GP-FSS values are shared across emulator seeds.
Usage: python isingemu/reference/diag_tc_precision/post_tc_supplement.py --output <new dir>
"""
import argparse, hashlib, json, math, statistics
from pathlib import Path

import isingemu

ROOT = isingemu.data_root()
# The stored lock and input records name files by their original relative locations; this table maps them to the
# data-root layout (the same table is in records/README.md).
OLD_TO_NEW = {'claude_tc/out_tc/': 'diag_tc_precision/', 'audit_experiments/runs/': 'diag_tc_precision/runs/',
              'audit_experiments/post_tc/': 'diag_tc_precision/post_tc/'}


def old_path(p):
    """Data-root path of a file named by its original (relative or absolute) location; None if not a released data file."""
    p = str(p)
    for old, new in OLD_TO_NEW.items():
        k = p.find(old)
        if k >= 0:
            return ROOT / (new + p[k + len(old):])
    return None
SEEDS = [101, 102, 103, 104, 105, 106, 107]
SIZES = [32, 64, 128]
CL_TARGETS = ['J015', 'J025', 'J050', 'J075']
ALL_TARGETS = ['NN'] + CL_TARGETS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mean(v):
    return statistics.mean(v) if v else None


def load_tc():
    r = json.loads((ROOT / 'diag_tc_precision/results.json').read_text())
    cells = {}  # (sim, variant, target, L) -> {x: dict(T, U, m, sU, sm)}
    for row in r['rows']:
        d = {}
        for c in row['cells']:
            if c is None or not c.get('resolved') or c.get('dU') is None or c.get('dm') is None:
                continue
            if not (math.isfinite(c['dU']) and math.isfinite(c['dm'])):
                continue
            d[c['x']] = dict(T=c['T'], U=abs(c['dU']), m=abs(c['dm']), sU=c['dU'], sm=c['dm'])
        cells[(row['sim'], row['variant'], row['target'], row['L'])] = d
    return r, cells


def gp_path(t):
    if t in ('J025', 'J075'):
        return ROOT / f'diag_tc_precision/post_tc/e2_{t}_blind_eval_20261009/results.json'
    return ROOT / f'diag_tc_precision/runs/e2_{t}_eval001/results.json'


def load_gp(tc_cells):
    """GP-FSS cells keyed like tc rows. x recovered by matching T to the tc truth_replica cells of the same (target, L)."""
    out, check = {}, {}
    for t in ALL_TARGETS:
        e = json.loads(gp_path(t).read_text())
        for L in SIZES:
            rep = tc_cells[('truth_replica', 'replica', t, L)]
            d = {}
            for c in e['baselines']['selected_small_validation']['cells']:
                if int(c['L']) != L or c.get('status') != 'scored':
                    continue
                xs = [x for x, v in rep.items() if abs(v['T'] - c['T']) < 1e-8]
                if len(xs) != 1:
                    continue
                d[xs[0]] = dict(T=c['T'], U=c['abs_U4'], m=c['relative_m2'], sU=c['delta_U4'],
                                sm=math.exp(c['delta_logm2']) - 1)
            out[('gpfss', 'gp', t, L)] = d
        # truth-consistency check: the GP-FSS evaluation's scoring of tc fss v2/est vs tc's own stored cells
        ref = e['reference_comparisons']['tc_fss_v2_est_same_small_data']['reference']['cells']
        dmax_U = dmax_m = 0.
        n = 0
        for c in ref:
            if c.get('status') != 'scored':
                continue
            tcc = tc_cells[('fss', 'fss_v2_est', t, int(c['L']))]
            xs = [x for x, v in tcc.items() if abs(v['T'] - c['T']) < 1e-8]
            if len(xs) != 1:
                continue
            v = tcc[xs[0]]; n += 1
            dmax_U = max(dmax_U, abs(v['U'] - c['abs_U4'])); dmax_m = max(dmax_m, abs(v['m'] - c['relative_m2']))
        check[t] = dict(n_cells=n, max_abs_diff_E_U=dmax_U, max_abs_diff_E_m=dmax_m, source=str(gp_path(t).relative_to(ROOT)))
    return out, check


def methods_for(target):
    m = {f'emu{s}_{v}': (f'emu{s}', v) for v in ('v1', 'v2') for s in SEEDS}
    m.update({'classical_v1': ('classical', 'v1'), 'classical_v2': ('classical', 'v2'),
              'fss_v2': ('fss', 'fss_v2_est'), 'gpfss': ('gpfss', 'gp'), 'floor': ('truth_replica', 'replica')})
    if target not in CL_TARGETS:
        m.pop('classical_v1'); m.pop('classical_v2')
    return m


def common_cells(allc, target, L, keys):
    maps = [allc.get(k + (target, L), {}) for k in keys]
    xs = sorted(set.intersection(*[set(m) for m in maps])) if maps else []
    ok = []
    for x in xs:
        Ts = [m[x]['T'] for m in maps]
        if max(Ts) - min(Ts) < 1e-8:
            ok.append(x)
    return ok


def errs(m, xs, key):
    return mean([m[x][key] for x in xs]) if xs and all(x in m for x in xs) else None


def summarise(allc, target, L, xs, names):
    out = {}
    for n, k in names.items():
        m = allc.get(k + (target, L), {})
        out[n] = dict(E_U=errs(m, xs, 'U'), E_m=errs(m, xs, 'm'))
    for v in ('v1', 'v2'):
        per = [out[f'emu{s}_{v}'] for s in SEEDS if f'emu{s}_{v}' in out]
        if per and all(p['E_m'] is not None for p in per):
            out[f'emu_{v}'] = dict(E_U=mean([p['E_U'] for p in per]), E_m=mean([p['E_m'] for p in per]),
                                   E_m_min=min(p['E_m'] for p in per), E_m_max=max(p['E_m'] for p in per),
                                   E_U_min=min(p['E_U'] for p in per), E_U_max=max(p['E_U'] for p in per), n_seeds=len(per))
    return out


def item1(allc):
    res = {}
    for L in SIZES:
        per_t = {}
        for t in CL_TARGETS:
            names = methods_for(t); xs = common_cells(allc, t, L, list(names.values()))
            per_t[t] = dict(common_x=xs, n_cells=len(xs), methods=summarise(allc, t, L, xs, names))
        keys = ['emu_v1', 'emu_v2', 'classical_v1', 'classical_v2', 'fss_v2', 'gpfss', 'floor']
        macro = {k: {q: mean([per_t[t]['methods'][k][q] for t in CL_TARGETS]) for q in ('E_U', 'E_m')} for k in keys}
        res[L] = dict(per_target=per_t, macro=macro)
    return res


def item2(allc):
    res = {}
    for t in ('J025', 'J075'):
        for L in SIZES:
            names = methods_for(t); xs = common_cells(allc, t, L, list(names.values()))
            s = summarise(allc, t, L, xs, names)
            g = s['gpfss']['E_m']
            s['n_seeds_v2_below_gpfss_E_m'] = sum(s[f'emu{q}_v2']['E_m'] < g for q in SEEDS)
            s['n_seeds_v2_below_gpfss_E_U'] = sum(s[f'emu{q}_v2']['E_U'] < s['gpfss']['E_U'] for q in SEEDS)
            res[f'{t}_L{L}'] = dict(common_x=xs, n_cells=len(xs), methods=s)
    return res


def item3(allc, noise_k=3.):
    """Size-doubling ratios on fixed x sets. Ratio is noise_limited if the denominator < noise_k x the truth-replica error
    on the same x set at the denominator size. Emulator: per unit (seed x target); others: per target."""
    sets = {'common': [-0.01, 0.0, 0.01], 'tref': [0.0]}
    groups = {'emu_v1': [(f'emu{s}', 'v1') for s in SEEDS], 'emu_v2': [(f'emu{s}', 'v2') for s in SEEDS],
              'classical_v1': [('classical', 'v1')], 'classical_v2': [('classical', 'v2')],
              'fss_v2': [('fss', 'fss_v2_est')], 'gpfss': [('gpfss', 'gp')]}
    res = {}
    for sname, xs in sets.items():
        for g, members in groups.items():
            targets = CL_TARGETS if g.startswith('classical') else ALL_TARGETS
            for q in ('E_U', 'E_m'):
                key = 'U' if q == 'E_U' else 'm'
                for a, b in zip(SIZES, SIZES[1:]):
                    used, limited, missing, ratios, units = [], 0, 0, [], []
                    for t in targets:
                        rep_a = allc[('truth_replica', 'replica', t, a)]
                        fl = errs(rep_a, xs, key)
                        for mem in members:
                            ma, mb = allc.get(mem + (t, a), {}), allc.get(mem + (t, b), {})
                            ea, eb = errs(ma, xs, key), errs(mb, xs, key)
                            if ea is None or eb is None or fl is None:
                                missing += 1; continue
                            lim = ea < noise_k * fl
                            r = eb / ea if ea > 0 else None
                            units.append(dict(unit=f'{mem[0]}_{t}', den=ea, num=eb, floor=fl, ratio=r, noise_limited=lim))
                            if lim:
                                limited += 1
                            elif r is not None:
                                ratios.append(r)
                    res[f'{sname}|{g}|{q}|{a}->{b}'] = dict(
                        median_ratio=statistics.median(ratios) if ratios else None,
                        min_ratio=min(ratios) if ratios else None, max_ratio=max(ratios) if ratios else None,
                        n_used=len(ratios), n_noise_limited=limited, n_missing=missing, units=units)
    return res


def item4():
    rows = []
    for s in SEEDS:
        e1 = json.loads((ROOT / f'diag_tc_precision/runs/e1a_s{s}_tc_001/results.json').read_text())
        src = [(old_path(p), h) for p, h in e1['source_sha256'].items()]   # code files are not released: not checkable
        src_ok = all(sha(q) == h for q, h in src if q is not None)
        ec = json.loads((ROOT / f'diag_tc_precision/data/ecal_emu{s}.json').read_text())
        cmp_ = e1['comparison']
        joint = cmp_['Eext']['sd_joint']; tcsd = ec['boot_sd']['Eext']
        rows.append(dict(seed=s, Eext=ec['Tce']['Eext'], Eext_e1a_point=e1['point']['estimators']['Eext'], E256=ec['Tce']['E256'],
                         sd_tc_ecal=tcsd, sd_tc_ecal_nboot=ec['n_boot'], sd_joint_e1a=joint, sd_split_e1a=cmp_['Eext']['sd_split_tc_style'],
                         ratio_tc_over_joint=tcsd / joint, ratio_split_over_joint=cmp_['Eext']['sd_split_tc_style'] / joint,
                         E256_sd_tc=ec['boot_sd']['E256'], E256_sd_joint=cmp_['E256']['sd_joint'],
                         Eext_minus_E256=ec['Tce']['Eext'] - ec['Tce']['E256'],
                         Eext_ci95_joint=e1['joint']['statistics']['Eext'].get('ci95'),
                         joint_valid=e1['joint_valid_replicates'], inputs_unchanged=src_ok))
    rel = [1 - r['sd_tc_ecal'] / r['sd_joint_e1a'] for r in rows]
    return dict(per_seed=rows, tc_sd_smaller_than_joint_mean=mean(rel), min=min(rel), max=max(rel))


def blind_lock():
    lock = (ROOT / 'diag_tc_precision/runs/E2_BLIND_LOCK.txt').read_text().splitlines()
    out = []
    for line in lock:
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            out.append(dict(file=parts[1], locked=parts[0], now=sha(old_path(parts[1])), match=sha(old_path(parts[1])) == parts[0]))
    return dict(lock_file_sha256=sha(ROOT / 'diag_tc_precision/runs/E2_BLIND_LOCK.txt'), entries=out)


def crosscheck(i1):
    r = json.loads((ROOT / 'diag_tc_precision/post_tc/e0_tc_final_20261009/results.json').read_text())['tc']
    out = []
    for s in r['shared_comparisons']:
        mine = i1[s['L']]['macro']; v = s['method']
        out.append(dict(method=v, L=s['L'], reanalysis_emulator_E_m=s['macro']['emulator']['E_m'], mine_emu_E_m=mine[f'emu_{v}']['E_m'],
                        reanalysis_classical_E_m=s['macro']['classical']['E_m'], mine_classical_E_m=mine[f'classical_{v}']['E_m'],
                        reanalysis_cells={k: len(x) for k, x in s['shared_cells'].items()},
                        mine_cells={t: i1[s['L']]['per_target'][t]['n_cells'] for t in CL_TARGETS}))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', required=True); a = ap.parse_args()
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'refusing existing output {out}')
    tc, cells = load_tc()
    gp, check = load_gp(cells); cells.update(gp)
    i1 = item1(cells)
    res = dict(tc_verdict=tc['verdict'], blind_lock=blind_lock(), truth_consistency=check, item1=i1, item2=item2(cells),
               item3=item3(cells), item4=item4(), reanalysis_crosscheck=crosscheck(i1),
               inputs={str(p.relative_to(ROOT)): sha(p) for p in [ROOT / 'diag_tc_precision/results.json'] + [gp_path(t) for t in ALL_TARGETS]},
               code_sha256=sha(__file__))
    out.mkdir(parents=True)
    (out / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(out / 'results.json')


if __name__ == '__main__':
    main()
