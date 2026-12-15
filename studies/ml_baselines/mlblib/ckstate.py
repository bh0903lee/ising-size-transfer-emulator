"""Rollout checkpoint STATE: what is saved and how it is restored (Audit R3-03, 2026-10-19; moved out of mlblib.ops).
NUMERICAL file: hashed into mlb.ROLL_CODE. The payload (coarse state/history, step index, sampler torch.Generator
state, global torch CPU/CUDA and NumPy RNG states, accumulators, elapsed time) and its restore decide whether a resumed
rollout performs exactly the same operations with exactly the same random numbers as an uninterrupted one
(tests/test_resume.py checks bitwise equality). File IO (atomic writes, invalidation records, claim fencing) is
delegated to mlblib.ops.

A checkpoint whose identity differs (job identity + runtime environment incl. HOST, see mlblib.numerics.env_ident:
cross-host resume is refused), whose checksum is bad or whose payload is unreadable is moved to invalidated/ (record
kept); a corrupted latest checkpoint falls back to the previous generation.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import ops
from .serial import torch_bytes

SCHEMA_CKPT = 'mlb_ckpt_v1'


def rng_state():
    st = dict(torch_cpu=torch.get_rng_state(), numpy=np.random.get_state())
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st['torch_cuda'] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st['torch_cpu']); np.random.set_state(st['numpy'])
    if 'torch_cuda' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['torch_cuda'])


class Checkpoint:
    """Resumable state of one rollout. path: <work>/<job>.ckpt.pt (+ .meta.json with sha and identity, + .prev.pt).
    identity: the job identity + runtime environment that must match for an exact resume. Saves at most every
    interval_s wall seconds (default from cfg exec.ckpt_interval_s) or, for tests, every MLB_CKPT_EVERY_STEPS steps.
    Every save first checks that this process still owns its runner claim (ops.fence; R3-02)."""

    def __init__(s, path, identity, base, interval_s=1200.):
        s.path = Path(path); s.meta = s.path.with_name(s.path.name + '.meta.json'); s.prev = s.path.with_name(s.path.stem + '.prev.pt')
        s.prev_meta = s.prev.with_name(s.prev.name + '.meta.json')
        s.identity = identity; s.isha = ops.sha_obj(identity); s.base = Path(base)
        env = os.environ.get('MLB_CKPT_EVERY_STEPS'); s.every = int(env) if env else None
        s.interval = float(interval_s); s.last = time.monotonic(); s.io_s = 0.; s.n_saves = 0; s.seg_saves = 0; s.bytes = 0
        s.events = []

    def _try(s, p, m):
        if not p.exists() or not m.exists():
            return None, 'missing'
        try:
            meta = json.loads(m.read_text())
        except Exception as e:   # noqa: BLE001
            return None, f'unreadable meta: {e}'
        if meta.get('identity_sha') != s.isha:
            return None, 'identity differs'
        if ops.sha_file(p) != meta.get('sha256'):
            return None, 'checksum differs (corrupted)'
        try:
            st = torch.load(p, map_location='cpu', weights_only=False)
        except Exception as e:   # noqa: BLE001
            return None, f'unreadable payload: {e}'
        if st.get('schema') != SCHEMA_CKPT or st.get('identity_sha') != s.isha:
            return None, 'payload identity differs'
        return st, 'ok'

    def load(s):
        for p, m, tag in ((s.path, s.meta, 'latest'), (s.prev, s.prev_meta, 'prev')):
            st, why = s._try(p, m)
            if st is not None:
                s.events.append(dict(event='resume', from_=tag, k=st['k'], utc=ops.utc())); return st
            if why != 'missing':
                ops.invalidate([p, m], f'checkpoint {tag} rejected: {why}', s.base, dict(identity_sha=s.isha))
                s.events.append(dict(event='reject', which=tag, why=why, utc=ops.utc()))
        return None

    def due(s, k):
        if s.every:
            return k % s.every == 0
        return time.monotonic() - s.last >= s.interval

    def save(s, payload):
        ops.fence('checkpoint save')   # before anything is moved: a fenced-out writer changes nothing
        t0 = time.monotonic()
        payload = dict(payload, schema=SCHEMA_CKPT, identity_sha=s.isha, identity=s.identity, saved_utc=ops.utc())
        data = torch_bytes(payload)
        if s.path.exists() and s.meta.exists():   # keep one previous generation
            os.replace(s.path, s.prev); os.replace(s.meta, s.prev_meta)
        ops.atomic_write_bytes(s.path, data)
        ops.atomic_write_json(s.meta, dict(sha256=ops.sha_bytes(data), identity_sha=s.isha, k=payload['k'], saved_utc=payload['saved_utc'], bytes=len(data)))
        dt = time.monotonic() - t0; s.io_s += dt; s.n_saves += 1; s.seg_saves += 1; s.bytes = len(data); s.last = time.monotonic()
        return dt

    def stats(s):
        return dict(ckpt_io_s=s.io_s, ckpt_n_saves=s.n_saves, ckpt_bytes=s.bytes, ckpt_interval_s=s.interval,
                    ckpt_every_steps=s.every, events=s.events)

    def remove(s):
        """After the final output is committed and verified the checkpoints are no longer needed; deleted only then."""
        ops.fence('checkpoint removal')
        for p in (s.path, s.meta, s.prev, s.prev_meta):
            if p.exists():
                p.unlink()
