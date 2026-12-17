"""prior_work_v3 stage C scoring, fix 1 (FIX_01_seed_range.md): runs the locked v3_score.py UNCHANGED through
`v3.py run --job score`, with one wrapper around the frozen dxi.score_P installed in memory (no file is edited).

Why: dxi.score_P (driven_xi/dxi.py, the 'seed_range' loop after the model blocks) groups model units into families by
role name (name.split('_s')[0]); the v3 role 'emu_s4' therefore falls into run A's 'emu' family and changes run A's
seed_range['emu'] maxima, which v3_score's run A reproduction check correctly refuses (v3_score.strip_new only removes
keys / list items that NAME the new role or family, not an aggregate that includes it).

Fix: after the frozen score_P returns, seed_range is recomputed with the SAME formula, the role of cfg_v3 drive.role
(emu_s4) assigned to its own family cfg_v3 drive.family ('D-v3') and every other unit to the family dxi gave it. Run A's
seed_range['emu'] is then computed over run A's units only (identical to dxi's own computation without emu_s4), and
seed_range['D-v3'] is a new key that strip_new removes before the comparison. Nothing else in the period block changes.
seed_range is dropped downstream anyway (lk_post / pw_post.convert); it only appears in score_v3.json.
The wrapper also records itself in score_families_v3.json (top-level 'v3_fix', a key the reproduction check does not
compare). Our LOCK.json, v3_score.py, dxi.py and every other locked / frozen file are unchanged; the lock is not redone.

Usage:  H2H_DEVICE=cpu CUDA_VISIBLE_DEVICES= python3 -B v3_score_fix1.py     (= v3.py run --job score, with the fix)
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3 as V3  # noqa: E402
import v3_score  # noqa: E402

dxi = v3_score.dxi
C3, _ = V3.load_cfg(HERE / 'cfg_v3.json')
ROLE, FAM = C3['drive']['role'], C3['drive']['family']
KS = ('r', 'E_m2', 'E_xi', 'xi_ratio', 'm2_ratio')            # = dxi.score_P
_score_P = dxi.score_P


def seed_range(o, Lt, role=ROLE, fam_new=FAM):
    """dxi.score_P's seed_range formula, with the units of `role` in family `fam_new`."""
    _f = dxi._f
    fam_of = lambda k, v: fam_new if k.rsplit('_L', 1)[0] == role else v['family']
    out = {}
    for fam in sorted({fam_of(k, v) for k, v in o['models'].items()}):
        main = [v for k, v in o['models'].items() if fam_of(k, v) == fam and v['L'] == Lt]
        out[fam] = {k: [_f(min(e[k]['point'] for e in main if e[k]['point'] is not None)), _f(max(e[k]['point'] for e in main if e[k]['point'] is not None))]
                    if any(e[k]['point'] is not None for e in main) else None for k in KS}
    return out


def score_P(cfg, P, drop, load, locked):
    o = _score_P(cfg, P, drop, load, locked)
    if ROLE in cfg['kernels']:                                # replay of run A alone: dxi's own seed_range, untouched
        o['seed_range'] = seed_range(o, cfg['target_L'])
    return o


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def install():
    dxi.score_P = score_P
    import pw_post
    _convert = pw_post.convert

    def convert(*a, **k):
        fr = _convert(*a, **k)
        fr['v3_fix'] = dict(note='FIX_01_seed_range.md: seed_range recomputed with the v3 role in its own family (run A units unchanged)',
                            fix_sha256=sha(__file__), v3_score_sha256=sha(HERE / 'v3_score.py'), dxi_sha256=sha(dxi.HERE / 'dxi.py'))
        return fr
    pw_post.convert = convert


def main(argv=None):
    V3.guard()                                                # the freeze check (v3_freeze check), as before every publish
    install()
    return V3.main(['run', '--job', 'score'] + list(argv or []))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
