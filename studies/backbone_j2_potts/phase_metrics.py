"""G1 post-processing (Audit r2-A G1-M03; PLAN.md 5.1): the phase-curve log error E_m2_phase on the FIXED evaluation
window, next to the existing score's all-record-times E_m2 (reported as E_m2_full_record; the score files are not changed).
CPU, after lock and score, on the NAS (reads the reference, like score).

  python -B phase_metrics.py --kind j2|potts --cfg CFG --out OUT [--nboot N]

Definitions (periodic protocols with a prespecified window_start; window W = cycles window_start .. n_periods-1):
  m2(t)          chain mean of m^2 at every record time (Q methods relax / fss_t: their predicted m2(t))
  c(phi)         proto.phase_curves(t, m2, p, W): mean over the window cycles at each record phase (frozen, unchanged)
  E_m2_phase     mean over phases of |log c_method(phi) - log c_ref(phi)|   (the N8 / N9 / G2 / N17 definition)
  E_m2_full_record = the score's proto.errors 'E_m2' = mean over ALL record times of |log m2_method(t) - log m2_ref(t)|
  bootstrap      nboot replicates; per replicate ONE stratified resample of the reference chains shared by every method,
                 and an independent stratified resample of each method's chains (h2hlib.score.strat_resample), as in the
                 score; interval = point +- 1.96 SD
  noise floor    mean E_m2_phase between two stratified halves of the reference chains (100 splits) x
                 sqrt((1/B_method + 1/B_ref) / (4/B_ref))  (dxi floor_of; deterministic Q methods: B_method = infinity)
  class          steady_state if the score's cycles report says the reference passed the periodic test on the window AND
                 the method did; otherwise finite_window (the value is then a finite-time-window diagnostic)
Writes <base>/phase_metrics.json next to the score file (J2: OUT/i9 or every OUT/subsets/<family>/i9; Potts: OUT).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bjplib  # noqa: E402

bjplib.use_mlb()
import proto  # noqa: E402  (frozen: phase_curves)
from h2hlib import lock  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402

SEED = 20261127


def curve(t, m2, p, W):
    return np.asarray(proto.phase_curves(t, m2, p, W), float)


def e_phase(c_model, c_ref):
    with np.errstate(all='ignore'):
        return float(np.mean(np.abs(np.log(c_model) - np.log(c_ref))))


def e_full(m2_model, m2_ref):
    with np.errstate(all='ignore'):
        return float(np.mean(np.abs(np.log(m2_model) - np.log(m2_ref))))


def bases(kind, cfg_path, out):
    """[(base folder, effective cfg of that base, external protocol run, units)] of one task output."""
    out = Path(out)
    if kind == 'j2':
        import j2_mlb
        c = json.loads((out / 'cfg_effective.json').read_text()); ext = j2_mlb.ext_dirs(c)[1]; r = []
        cands = [(out / 'i9', c)] + [(q.parent / 'i9', json.loads((q.parent / 'cfg_effective.json').read_text()))
                                     for q in sorted((out / 'subsets').glob('*/cfg.json'))]
        for b, cc in cands:
            if (b / 'LOCK.json').exists():
                r.append((b, cc, ext, [f'{f}_s{j}' for f in sorted(cc['families']) for j in cc['model_seeds']]))
        return r
    import pbb
    c = json.loads((out / 'cfg_effective.json').read_text()); ext = pbb.ref_dirs(c)[1]
    return [(out, c, ext, list(pbb.units(c)))] if (out / 'LOCK.json').exists() else []


def compute(base, cfg, ext, units, nboot, allow_ext=False):
    v = lock.verify(base / 'LOCK.json', base); bad = {k: v[k] for k in lock.PREFLIGHT_KEYS if v[k]}
    if bad:
        raise RuntimeError(f'{base}: our lock does not verify: {bad}')
    ve = lock.verify(ext / 'LOCK.json', ext); tm = lock.verify_truth_manifest(ext, ve['lock_sha256'])
    if not (ve['ok'] and tm['ok']) and not allow_ext:
        raise RuntimeError(f'{ext}: external lock / truth manifest do not verify')
    sp = base / ('score_i9.json' if (base / 'score_i9.json').exists() else 'score.json'); sc = json.loads(sp.read_text())
    Pe = lock.Locked(ext / 'LOCK.json', ext); Po = lock.Locked(base / 'LOCK.json', base); ec = json.loads((ext / 'cfg_effective.json').read_text())
    ev = dict(ec['eval'], **(cfg.get('i9_eval_override') or cfg.get('eval_override') or {}))
    names = [p['name'] for p in ec['protocols'] if not (cfg.get('i9_protocols') or cfg.get('protocols')) or p['name'] in (cfg.get('i9_protocols') or cfg.get('protocols'))]
    res = dict(schema='g1_phase_metrics_v1', definition=__doc__.split('Definitions')[1].split('Writes')[0].strip(), score_file=str(sp),
               score_sha256=lock.sha256(sp), our_lock_sha256=v['lock_sha256'], external_lock_ok=bool(ve['ok']), protocols={})
    for p in ec['protocols']:
        if p['name'] not in names or p.get('kind') != 'periodic' or 'window_start' not in p:
            continue
        W = list(range(int(p['window_start']), int(p['n_periods'])))
        for L in p.get('sizes', ev['sizes']):
            key = f"{p['name']}_L{L}"; tr = dict(np.load(ext / 'truth' / f'truth_{key}.npz')); t = tr['t']; mt = tr['m'] ** 2; Bt = mt.shape[1]
            K = {n: Pe.npz(f'pred/{n}_{key}.npz')['m'] ** 2 for n in ec['kernels']}
            K.update({m: Po.npz(f'pred/{m}_{key}.npz')['m'] ** 2 for m in units if f'pred/{m}_{key}.npz' in Po.rec['predictions']})
            Q = {n: Pe.npz(f'pred/{n}_{key}.npz')['m2'] for n in ('relax', 'fss_t')}
            ref = curve(t, mt.mean(1), p, W); rs = np.random.RandomState(SEED)
            pt = {n: e_phase(curve(t, x.mean(1), p, W), ref) for n, x in K.items()}; pt.update({n: e_phase(curve(t, q, p, W), ref) for n, q in Q.items()})
            full = {n: e_full(x.mean(1), mt.mean(1)) for n, x in K.items()}; full.update({n: e_full(q, mt.mean(1)) for n, q in Q.items()})
            boots = {n: [] for n in pt}
            for _ in range(nboot):
                i = strat_resample(rs, Bt); r_ = curve(t, mt[:, i].mean(1), p, W)
                for n, x in K.items():
                    boots[n].append(e_phase(curve(t, x[:, strat_resample(rs, x.shape[1])].mean(1), p, W), r_))
                for n, q in Q.items():
                    boots[n].append(e_phase(curve(t, q, p, W), r_))
            half = []
            for _ in range(100):
                a, b = strat_halves(rs, Bt); half.append(e_phase(curve(t, mt[:, a].mean(1), p, W), curve(t, mt[:, b].mean(1), p, W)))
            hs = float(np.mean(half)); cyc = (sc['protocols'].get(key) or {}).get('cycles') or {}
            truth_ok = bool((cyc.get('truth_test') or {}).get('passed'))
            ent = dict(window_cycles=W, n_ref_chains=int(Bt), half_split=hs, methods={})
            for n in pt:
                Bp = K[n].shape[1] if n in K else math.inf
                f = math.sqrt(((0 if math.isinf(Bp) else 1 / Bp) + 1 / Bt) / (4 / Bt)); sd = float(np.nanstd(boots[n], ddof=1))
                st = ((cyc.get('methods') or {}).get(n) or {}).get('stationary_test') or {}
                ent['methods'][n] = dict(E_m2_phase=pt[n], E_m2_phase_ci95=[pt[n] - 1.96 * sd, pt[n] + 1.96 * sd], E_m2_phase_sd=sd,
                                         noise_floor=hs * f, multiple_of_floor=pt[n] / (hs * f) if hs * f > 0 else None,
                                         E_m2_full_record=full[n], E_m2_full_record_score=((sc['protocols'].get(key) or {}).get('summary', {}).get(n) or {}).get('E_m2', {}).get('point'),
                                         n_chains=None if math.isinf(Bp) else int(Bp),
                                         **{'class': 'steady_state' if truth_ok and st.get('passed') else 'finite_window'})
            res['protocols'][key] = ent
    (base / 'phase_metrics.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kind', required=True, choices=['j2', 'potts']); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--nboot', type=int); a = ap.parse_args(argv)
    bs = bases(a.kind, a.cfg, a.out)
    if not bs:
        raise SystemExit('no locked output found')
    for base, cfg, ext, units in bs:
        nb = a.nboot or int(cfg.get('nboot_i9', cfg.get('nboot', 1000)))
        allow = bool(cfg.get('smoke_allow_external_integrity_failure') or cfg.get('allow_external_integrity_failure'))
        r = compute(base, cfg, ext, units, nb, allow)
        print(base, {k: {n: round(v['E_m2_phase'], 4) for n, v in e['methods'].items()} for k, e in r['protocols'].items()}, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
