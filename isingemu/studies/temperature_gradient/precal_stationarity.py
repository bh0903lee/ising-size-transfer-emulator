"""Pre-freeze calibration of the stationarity test of the temperature-gradient study at the main size.

Question: with the candidate main eval settings (chains / burn / nrec of cfg 'eval'), is the MICROSCOPIC reference of
every geometry x truth mode classified 'equivalent' (stationary) by h2hlib.stationarity.profile_diagnostics with the
prespecified tolerances? A 'nonstationary' truth makes the geometry non-comparable in the main run, so burn/nrec must be
fixed before the freeze. Runs: profile_run('truth', ...) with RNG labels 'precal|<rep>' (the main truth label contains
the LOCK digest, so the streams never coincide). No kernel, no classical method and no matched-comparison output is run or read; only
the stationarity status and its drift/group statistics are reported (no interface metric).
The kernels' own stationarity is deliberately NOT checked here (a method property must not be seen before the freeze;
the main run reports it).
Usage: python precal_stationarity.py CFG OUTDIR REPS [run|analyse]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import isingemu  # noqa: E402

HERE = Path(__file__).resolve().parent
isingemu.use('temperature_gradient')
import inh  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.stationarity import profile_diagnostics  # noqa: E402


def run(cfg, out, reps):
    out.mkdir(parents=True, exist_ok=True); ev = cfg['eval']; tm = {}
    J2 = Contract(inh.resolve_from(HERE, cfg['contract']), verify=False).cfg['J2']
    for r in range(reps):
        for geo in cfg['geometries']:
            for mode in cfg['truth_modes']:
                f = out / f"precal_{mode}_{geo['name']}_r{r}.npz"
                if f.exists():
                    continue
                t0 = time.time(); d = inh.profile_run('truth', None, geo, ev['chains'], ev['burn'], ev['nrec'], f'precal|{r}', mode=mode, J2=J2)
                np.savez(f, **d); tm[f.stem] = time.time() - t0; print(f.stem, f'{tm[f.stem]:.0f}s', flush=True)
    tp = out / 'run_timing.json'; old = json.loads(tp.read_text()) if tp.exists() else {}; old.update(tm); tp.write_text(json.dumps(old, indent=1))


def analyse(cfg, out, reps):
    stc = cfg.get('stationarity'); res = dict(eval=cfg['eval'], stationarity_cfg=stc, cells={})
    lines = ['# Temperature-gradient pre-freeze stationarity calibration of the microscopic reference (L128)', '',
             f"eval {json.dumps(cfg['eval'])}; tolerances {json.dumps(stc)}; {reps} independent runs (RNG 'precal|r', not the main truth).", '',
             '| geometry | mode | statuses over reps | drift_a CI (rep 0) | group_spread_a CI (rep 0) |', '|---|---|---|---|---|']
    for geo in cfg['geometries']:
        for mode in cfg['truth_modes']:
            ds = [profile_diagnostics(dict(np.load(out / f"precal_{mode}_{geo['name']}_r{r}.npz")), stc) for r in range(reps)]
            key = f"{mode}_{geo['name']}"; res['cells'][key] = [dict(status=d['status'], ci=d['ci'], point=d['point']) for d in ds]
            st = [d['status'] for d in ds]; c0 = ds[0]['ci']
            fmt = lambda v: '[' + ', '.join(f'{x:.4f}' for x in v) + ']'
            lines.append(f"| {geo['name']} | {mode} | {st} | {fmt(c0['drift_a'])} | {fmt(c0['group_spread_a']) if 'group_spread_a' in c0 else '-'} |")
    (out / 'precal.json').write_text(json.dumps(res, indent=1, default=float)); (out / 'precal.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); reps = int(sys.argv[3]); what = sys.argv[4] if len(sys.argv) > 4 else 'both'
    if what in ('run', 'both'):
        run(cfg, out, reps)
    if what in ('analyse', 'both'):
        analyse(cfg, out, reps)
