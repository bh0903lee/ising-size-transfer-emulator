"""Pre-freeze calibration of the periodic-stationarity test at the main size (L128).

Purpose: delta_phase 0.15 and chains 660 are calibrated on L32/L48 pilots only (calib_periodic.py); this script checks them at L128.
What is simulated: microscopic heat-bath runs of the periodic protocols of the candidate main config (hyst, hystslow) at
L128 with RNG labels 'precal|<rep>' (never used by proto.py: the main truth/pilot labels contain the LOCK digest). No
kernel, no classical method and no matched-comparison output is run or read; only the stationarity test's pass rates are reported (no loop
area or any other quantity a method is scored on is written to the report). These runs are NOT the main pilot/truth.

Analyses per protocol and delta_phase in DELTAS:
  A  window selection: select_window on each independent pilot (as the main pilot would) -> distribution of the window
     start, fraction with no window.
  B  pipeline emulation: window W fixed on pilot r, the test applied to the independent run r+1 on W (as the main scored
     truth is tested on the pilot window) -> pass rate (a fail means: no loop-area comparison in the main run).
  C  exact null: each chain's cycles inside the fixed window 2..n-1 randomly permuted (exactly periodic-stationary), no
     chain resampling -> pass rate of the full test, per check.
  Chain dependence: 330 (half of a run, no replacement), 660 (one run), 1320 (two independent runs concatenated).
Usage: python precal_periodic.py CFG OUTDIR REPS [run|analyse]   (run needs a GPU; analyse is CPU, reads OUTDIR only)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import isingemu  # noqa: E402

HERE = Path(__file__).resolve().parent
isingemu.use('driven_protocols')
import proto  # noqa: E402

DELTAS = (.10, .15, .20)
L = int(__import__("os").environ.get("PRECAL_L", 128))


def periodic_protocols(cfg):
    return [p for p in cfg['protocols'] if p['kind'] == 'periodic' and L in proto.sizes_of(p, cfg['eval'])]


def run(cfg, out, reps):
    out.mkdir(parents=True, exist_ok=True); ev = cfg['eval']; tm = {}
    from h2hlib.contract import Contract
    J2 = Contract(proto.inh.resolve_from(HERE, cfg['contract']), verify=False).cfg['J2']
    for p in periodic_protocols(cfg):
        for r in range(reps):
            f = out / f"precal_{p['name']}_L{L}_r{r}.npz"
            if f.exists():
                continue
            t0 = time.time(); d = proto.run_protocol('truth', None, L, p, ev['chains'], proto.burn_of(p, ev), f'precal|{r}', J2=J2)
            np.savez(f, **d); tm[f.stem] = time.time() - t0; print(f.stem, f'{tm[f.stem]:.0f}s', flush=True)
    tp = out / 'run_timing.json'; old = json.loads(tp.read_text()) if tp.exists() else {}; old.update(tm); tp.write_text(json.dumps(old, indent=1))


def permuted(d, p, w, rng):
    cyc = proto.cycle_of(d['t'], p); m, ec = d['m'].copy(), d['ec'].copy()
    for b in range(m.shape[1]):
        perm = rng.permutation(w); mm, ee = m[:, b].copy(), ec[:, b].copy()
        for cw, cp in zip(w, perm):
            m[cyc == cw, b] = mm[cyc == cp]; ec[cyc == cw, b] = ee[cyc == cp]
    return dict(d, m=m, ec=ec)


def sub(d, j):
    return dict(d, m=d['m'][:, j], ec=d['ec'][:, j])


def cat(a, b):
    return dict(a, m=np.concatenate([a['m'], b['m']], 1), ec=np.concatenate([a['ec'], b['ec']], 1))


def analyse(cfg, out, reps):
    pc0 = dict(proto.PERIODIC, **cfg['periodic']); rng = np.random.default_rng(20261016); res = dict(tolerances=pc0, L=L, protocols={})
    for p in periodic_protocols(cfg):
        runs = [dict(np.load(out / f"precal_{p['name']}_L{L}_r{r}.npz")) for r in range(reps)]; n = p['n_periods']
        ws = os.environ.get('PRECAL_WFIX_START', '2'); wfix = list(range(n // 3 if ws == 'third' else int(ws), n))   # fixed window start: 2 by default; 'third' -> n // 3 (past the transient)
        res.setdefault('fixed_window_start', {})[p['name']] = wfix[0]
        B = runs[0]['m'].shape[1]; sets = {f'{B // 2}': [sub(d, np.arange(B // 2)) for d in runs] + [sub(d, np.arange(B // 2, B)) for d in runs],
                                           f'{B}': runs, f'{2 * B}': [cat(runs[i], runs[i + 1]) for i in range(0, reps - 1, 2)],
                                           f'{3 * B}': [cat(cat(runs[i], runs[i + 1]), runs[i + 2]) for i in range(0, reps - 2, 3)]}
        e = {}
        for dp in DELTAS:
            pc = dict(pc0, delta_phase=dp); ent = {}
            for nch, ds in sets.items():
                rs = lambda i: np.random.RandomState(1000 + i)
                sel = [proto.select_window(d['t'], d['T'], d['m'], d['ec'], p, pc) for d in ds]
                starts = [s[0][0] if s[0] else None for s in sel]
                pipe = []
                for i in range(len(ds) - 1):   # W from run i, test the independent run i+1 on W
                    W = sel[i][0]
                    pipe.append(bool(W) and proto.periodic_test(ds[i + 1]['t'], ds[i + 1]['T'], ds[i + 1]['m'], ds[i + 1]['ec'], p, W, pc, rs=rs(i))['passed'])
                nul = [proto.periodic_test(d['t'], d['T'], dd['m'], dd['ec'], p, wfix, pc, rs=rs(i))
                       for i, d in enumerate(ds) for dd in [permuted(d, p, wfix, rng)]]
                raw = [proto.periodic_test(d['t'], d['T'], d['m'], d['ec'], p, wfix, pc, rs=rs(i)) for i, d in enumerate(ds)]
                ent[nch] = dict(n_sets=len(ds), window_start=starts, no_window=float(np.mean([s is None for s in starts])),
                                pipeline_pass=float(np.mean(pipe)) if pipe else None, n_pipeline=len(pipe),
                                null_pass=float(np.mean([x['passed'] for x in nul])),
                                null_checks={k: float(np.mean([x['checks'][k] for x in nul])) for k in nul[0]['checks']},
                                raw_fixed_window_pass=float(np.mean([x['passed'] for x in raw])),
                                raw_checks={k: float(np.mean([x['checks'][k] for x in raw])) for k in raw[0]['checks']})
                print(p['name'], dp, nch, json.dumps({k: v for k, v in ent[nch].items() if k != 'window_start'}), flush=True)
            e[f'delta_phase_{dp}'] = ent
        res['protocols'][p['name']] = e
    (out / 'precal.json').write_text(json.dumps(res, indent=1))
    lines = ['# Driven-protocols pre-freeze calibration of the periodic-stationarity test at L128', '',
             f"{reps} independent microscopic runs per protocol (RNG 'precal|r', not the main pilot/truth); tolerances "
             f"{json.dumps({k: pc0[k] for k in ('delta_cycle', 'delta_window', 'area_floor', 'min_cycles', 'nb')})}; fixed window for C/D = cycles start..n-1 with start {res['fixed_window_start']}.", '',
             'A = fraction of runs whose own window selection finds NO window; B = pipeline pass (W from run i, run i+1 tested on W);',
             'C = exact-null pass (cycles permuted within chain); D = raw pass on the fixed window.', '',
             '| protocol | δ_phase | chains | sets | A no-window | B pipeline | C null | D raw | binding checks in C (rate < 1) |', '|---|---|---|---|---|---|---|---|---|']
    for pn, e in res['protocols'].items():
        for dk, ent in e.items():
            for nch, x in ent.items():
                bind = {k: round(v, 2) for k, v in x['null_checks'].items() if v < 1}
                pp = '-' if x['pipeline_pass'] is None else f"{x['pipeline_pass']:.2f}"
                lines.append(f"| {pn} | {dk.split('_')[-1]} | {nch} | {x['n_sets']} | {x['no_window']:.2f} | "
                             f"{pp} | {x['null_pass']:.2f} | {x['raw_fixed_window_pass']:.2f} | {bind} |")
    (out / 'precal.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); reps = int(sys.argv[3]); what = sys.argv[4] if len(sys.argv) > 4 else 'both'
    if what in ('run', 'both'):
        run(cfg, out, reps)
    if what in ('analyse', 'both'):
        analyse(cfg, out, reps)
