"""G2 long-wavelength structure factor (PLAN.md r2 section 5.1): the N9 analysis studies/driven_xi_long/sk_long.py,
IMPORTED UNCHANGED and pointed at the G2 outputs. Read-only, CPU, after the runs are DONE.

  python -B sk_c012.py [--studies G2c1 G2c2] [--map NAME=OUTDIR ...] [--out DIR]

sk_long.study(name, out) does everything numerical (lock + truth manifest verification, modes with wavelength > 24,
E_S, bootstrap, noise floor, ratio); this wrapper only replaces sk_long's two module constants by assignment (the
file is not modified): STUDIES (name -> output folder) and HERE (the output parent, so results go to <DIR>/SK_OUT
here, never into driven_xi_long/). The study name enters sk_long's bootstrap seeds (rs_of(name, ...)), so the names
G2c1, G2c2 (r4; G2c0 no longer used) give streams disjoint from N8 and N9. --map is for tests (e.g. N9=../driven_xi_long/OUT reproduces
the N9 rows exactly).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SK = HERE.parent / 'driven_xi_long'
sys.path.insert(0, str(SK))
import sk_long  # noqa: E402  (frozen N9 analysis; listed in N9's FREEZE_MANIFEST)

DEFAULT = {f'G2c{k}': HERE / f'OUT_c{k}' for k in (1, 2)}   # r4: contract 0 = N9 (its rows: driven_xi_long/SK_OUT, study N9)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--studies', nargs='*'); ap.add_argument('--map', nargs='*', default=[]); ap.add_argument('--out', default=str(HERE))
    a = ap.parse_args(argv)
    studies = dict(DEFAULT); studies.update({m.split('=', 1)[0]: Path(m.split('=', 1)[1]).resolve() for m in a.map})
    names = a.studies or (list(DEFAULT) if not a.map else [m.split('=', 1)[0] for m in a.map])
    sk_long.STUDIES = studies; sk_long.HERE = Path(a.out).resolve(); sk_long.HERE.mkdir(parents=True, exist_ok=True)
    sk_long.main(['--studies'] + names)
    od = sk_long.HERE / 'SK_OUT'
    (od / 'sk_c012_meta.json').write_text(json.dumps(dict(
        plan='studies/driven_long_c12/PLAN.md r2 section 5.1 (the "plan" field inside sk_long.json is sk_long.py\'s own N9 text)',
        studies={n: str(studies[n]) for n in names}, sk_long_sha256=hashlib.sha256((SK / 'sk_long.py').read_bytes()).hexdigest(),
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
