"""Add-on to the Eext uncertainty comparison (item4) of post_tc_supplement.py: joint-bootstrap SD of Eext and of
(Eext - E256) per seed, from the stored joint draws (data root: diag_tc_precision/runs/e1a_s{seed}_tc_001/results.json,
draws.estimators = [E128, E256, Eext]). Read-only.
Names: tc = the tc precision diagnostic (tc.py); E128, E256, Eext = its emulator critical-temperature estimators (two
Binder crossings and their extrapolation); e1a_* = runs holding the joint chain bootstrap of these estimators.
Usage: python isingemu/reference/diag_tc_precision/item4_eext_diff.py --output <new json file>"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import isingemu
ROOT = isingemu.data_path('diag_tc_precision')
ap = argparse.ArgumentParser(); ap.add_argument('--output', required=True); a = ap.parse_args()
out = Path(a.output)
if out.exists():
    raise SystemExit('refusing existing output')
rows = []
for s in range(101, 108):
    p = ROOT / f'runs/e1a_s{s}_tc_001/results.json'
    r = json.loads(p.read_text()); est = np.array(r['draws']['estimators'], float)
    ok = np.all(np.isfinite(est), 1); e = est[ok]
    pt = r['point']['estimators']; ec = json.loads((ROOT / f'data/ecal_emu{s}.json').read_text())
    d = e[:, 2] - e[:, 1]
    rows.append(dict(seed=s, n=int(ok.sum()), Eext=pt['Eext'], E256=pt['E256'], sd_joint_Eext=float(e[:, 2].std(ddof=1)),
                     sd_tc_Eext=ec['boot_sd']['Eext'], diff=pt['Eext'] - pt['E256'], sd_joint_diff=float(d.std(ddof=1)),
                     z_diff=(pt['Eext'] - pt['E256']) / float(d.std(ddof=1)), corr_E256_Eext=float(np.corrcoef(e[:, 1], e[:, 2])[0, 1]),
                     source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
res = dict(rows=rows, mean_joint_over_tc_minus_1=float(np.mean([r['sd_joint_Eext'] / r['sd_tc_Eext'] - 1 for r in rows])),
           range_joint_over_tc_minus_1=[float(min(r['sd_joint_Eext'] / r['sd_tc_Eext'] - 1 for r in rows)), float(max(r['sd_joint_Eext'] / r['sd_tc_Eext'] - 1 for r in rows))])
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
