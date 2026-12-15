"""GPU card identity, failure accounting and quarantine (docs/GPU_FAULT_POLICY.md, user 2026-11-27).

  card_info(gpu)        {host, gpu, uuid}; uuid from nvidia-smi (or the env LK_CARD_UUID, set for children and tests)
  failed_on(recs, card) the records of `recs` made on this card (same host and uuid; dxi records: same host:gpu key)
  should_quarantine     True when failures of >= 2 DISTINCT jobs were recorded on the card
  quarantine(out, card) writes OUT/QUARANTINE_<host>_<uuid> (json: card, jobs, time); quarantined(out, card) reads it
A quarantined card's worker stops and takes no further job; a person checks the card and removes the file.
"""
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from .aio import put_json, read_json

N_JOBS_QUARANTINE = 2


def card_uuid(gpu):
    if os.environ.get('LK_CARD_UUID'):
        return os.environ['LK_CARD_UUID']
    if gpu is None or str(gpu) in ('', 'cpu', 't'):
        return f'cpu-{socket.gethostname()}'
    try:
        r = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        u = r.stdout.strip()
        return u if r.returncode == 0 and u else f'unknown-{socket.gethostname()}-g{gpu}'
    except Exception:
        return f'unknown-{socket.gethostname()}-g{gpu}'


def card_info(gpu=None):
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES') if gpu is None else gpu
    return dict(host=socket.gethostname(), gpu=None if gpu is None else str(gpu), uuid=card_uuid(gpu))


def _key(card):
    return f"{card['host']}_{card['uuid']}".replace('/', '_').replace(' ', '_')


def same_card(rec, card):
    if rec.get('uuid'):
        return rec.get('host') == card['host'] and rec['uuid'] == card['uuid']
    return rec.get('card') == f"{card['host']}:{card['gpu']}"           # dxi fail records: card = host:gpu index


def failed_on(recs, card):
    return [r for r in recs if same_card(r, card)]


def should_quarantine(recs, card):
    return len({r.get('job') for r in failed_on(recs, card)}) >= N_JOBS_QUARANTINE


def quarantine_path(out, card):
    return Path(out) / f'QUARANTINE_{_key(card)}'


def quarantined(out, card):
    return quarantine_path(out, card).exists()


def quarantine(out, card, recs, note=''):
    jobs = sorted({r.get('job') for r in failed_on(recs, card)})
    put_json(quarantine_path(out, card), dict(card=card, jobs=jobs, n_jobs=len(jobs), note=note, written=time.strftime('%F %T'),
                                              policy='docs/GPU_FAULT_POLICY.md: failures of >= 2 distinct jobs on one card; '
                                                     'remove this file after checking the card'), indent=1)
    return quarantine_path(out, card)


def dxi_fail_records(out):
    """dxi's OUT/fail/<job>.<hex>.json (card = host:gpu) as dicts with the job id added."""
    recs = []
    for f in sorted((Path(out) / 'fail').glob('*.json')):
        r, _ = read_json(f)
        if r is not None and r.get('card'):
            recs.append(dict(r, job=f.name.split('.')[0]))
    return recs
