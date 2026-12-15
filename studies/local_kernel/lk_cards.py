"""Card gate of the N16 large-system workers (docs/GPU_FAULT_POLICY.md). Run by lk_dxi_worker.sh before every
start/restart of a dxi worker on a card:

  python -B lk_cards.py dxi_gate --out OUT_dxi --gpu G     exit 0 card may work; 6 card quarantined (file written / exists)

It records the card (host, GPU index, UUID) in OUT_dxi/cards/<host>_g<G>.json (dxi's own fail / done records carry
host:GPU only; this file maps them to the card UUID), and quarantines the card when dxi's fail records show failures of
2 distinct jobs on it. dxi itself never reruns a job on a card where it failed (dxi.worker, failed_cards).
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lklib import cards  # noqa: E402
from lklib.aio import put_json  # noqa: E402


def dxi_gate(out, gpu):
    out = Path(out); card = cards.card_info(str(gpu)); (out / 'cards').mkdir(parents=True, exist_ok=True)
    put_json(out / 'cards' / f"{card['host']}_g{gpu}.json", dict(card, seen=time.strftime('%F %T')), indent=1)
    if cards.quarantined(out, card):
        print('card quarantined:', cards.quarantine_path(out, card)); return 6
    recs = cards.dxi_fail_records(out)
    if cards.should_quarantine(recs, card):
        p = cards.quarantine(out, card, recs, note='dxi fail records'); print('card quarantined now:', p); return 6
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['dxi_gate']); ap.add_argument('--out', required=True); ap.add_argument('--gpu', required=True)
    a = ap.parse_args(); sys.exit(dxi_gate(a.out, a.gpu))
