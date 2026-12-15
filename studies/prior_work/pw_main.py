"""Main-model identity (pwlib/mainmodel.py): the single cfg entry cfg_pw.json 'main_model' and its derived fields.

  python -B pw_main.py check            exit 0 iff cfg_pw.json and both dxi templates agree with main_model (hashes too)
  python -B pw_main.py sync [--key K]   (optionally set main_model.key = K) re-hash the N13 nets and rewrite refs,
                                        ref_spec and the templates' emulators / pw_groups / main-model pw_pairs side
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pwlib import mainmodel as MM  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['check', 'sync']); ap.add_argument('--cfg', default=str(HERE / 'cfg_pw.json')); ap.add_argument('--key')
    a = ap.parse_args(argv); p = Path(a.cfg)
    if a.cmd == 'sync':
        c = json.loads(p.read_text()); old = c['main_model']['key'] if a.key else None   # None: the key the derived fields still carry
        if a.key:
            c['main_model']['key'] = a.key; p.write_text(json.dumps(c, indent=1) + '\n')
        for f in MM.sync(p, old):
            print('wrote', f)
    bad = MM.check(json.loads(p.read_text()), MM.load_templates())
    print('main model', json.loads(p.read_text())['main_model']['key'], 'consistent' if not bad else 'INCONSISTENT:\n  ' + '\n  '.join(bad))
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
