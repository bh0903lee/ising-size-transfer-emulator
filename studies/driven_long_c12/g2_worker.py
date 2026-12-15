"""G2 worker wrapper around the FROZEN studies/driven_xi/dxi.py (Audit code re-audit 12-05, R03). dxi.py is not edited.

  cd studies/driven_xi && CUDA_VISIBLE_DEVICES=<UUID> H2H_DEVICE=cuda python -B ../driven_long_c12/g2_worker.py worker --cfg ../driven_long_c12/cfg_c<k>.json --out ../driven_long_c12/OUT_c<k>

Started by g2_launch_lib.sh wcmd instead of `dxi.py worker`. It runs dxi.main unchanged, with ONE addition: the card
quarantine of GPU_FAULT_POLICY.md 2 is checked synchronously before EVERY claim, not only when the shell loop restarts
the worker. dxi.worker calls dxi.gpu_preflight(cfg) once per claim round, before claiming; this wrapper replaces that
module attribute (in this process only) by a guard that first
  1. refuses when <G2 root>/QUARANTINE_<host>_<card> exists (card = dxi.card_id() = host:<CUDA_VISIBLE_DEVICES>, i.e.
     host:<UUID> under UUID pinning; file name = g2_ops.qname, the name the watcher writes and wcmd checks), and
  2. counts the DISTINCT failed jobs of this card in OUT_c1/fail and OUT_c2/fail (g2_ops.fail_counts, the watcher's
     rule); at >= 2 it writes the quarantine file now (g2_ops.quarantine) and refuses,
and only then runs the original CUDA preflight. A refusal raises dxi.CardUnusable, so dxi.worker claims nothing and
returns 3; this wrapper then exits 6 (quarantined), and the wcmd loop stops for this card. A job that is already
running is never killed. Any other path (driver, plan, scoring) is plain dxi.main.
Environment G2_ROOT (tests only): the folder holding OUT_c1, OUT_c2 and the QUARANTINE files (default: this folder).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'driven_xi')); sys.path.insert(0, str(HERE))
import dxi  # noqa: E402  (frozen; only gpu_preflight is wrapped, in this process)
import g2_ops  # noqa: E402

EXIT_QUARANTINED = 6
STATE = dict(quarantined=None)


def root():
    return Path(os.environ.get('G2_ROOT') or HERE).resolve()


def quarantine_reason(r=None):
    """None if this card may take a job; else the reason (the quarantine file is written when the count reaches 2)."""
    r = r or root(); card = dxi.card_id(); q = r / g2_ops.qname(card)
    if q.exists():
        return f'{card}: {q.name} exists'
    jobs = g2_ops.fail_counts(r).get(card, set())
    if len(jobs) >= 2:
        g2_ops.quarantine(r)
        return f'{card}: failures of {len(jobs)} distinct jobs {sorted(jobs)[:4]} -> {q.name}'
    return None


def install():
    """Wrap dxi.gpu_preflight (idempotent). Returns the original."""
    orig = getattr(dxi.gpu_preflight, '_g2_orig', dxi.gpu_preflight)

    def guarded(cfg):
        why = quarantine_reason()
        if why:
            STATE['quarantined'] = why
            raise dxi.CardUnusable(f'QUARANTINED (GPU_FAULT_POLICY 2, checked before the claim): {why}')
        return orig(cfg)
    guarded._g2_orig = orig
    dxi.gpu_preflight = guarded
    return orig


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    install(); STATE['quarantined'] = None
    rc = dxi.main(argv) or 0
    if argv and argv[0] == 'worker' and STATE['quarantined']:
        print(f'card quarantined: {STATE["quarantined"]}: exit {EXIT_QUARANTINED}', flush=True)
        return EXIT_QUARANTINED
    return rc


if __name__ == '__main__':
    sys.exit(main())
